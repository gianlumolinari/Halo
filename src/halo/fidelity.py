"""The same trajectory in models of increasing detail: two bodies, CR3BP, ER3BP,
BCR4BP, the DE440 ephemeris, and DE440 with J2 and sunlight pressure.

compare_models(mode="open_loop"): the same initial state in every model; distance
    and velocity difference from a reference model, change of the Jacobi constant.
compare_models(mode="transition"): the trajectory is corrected in each model by
    multiple shooting; residual, distance and the correction Δv.
sweep_model_parameter: one parameter of the ER3BP or BCR4BP over a range.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import constants as C
from . import cr3bp, spice
from .models import BCP, CR3BP, ER3BP, EphemerisNBody, TwoBody
from .propagate import propagate
from .time import Epoch

# ------------------------------------------------------------- model metadata
MODEL_META: dict[str, dict] = {
    "kepler": dict(
        label="Two bodies",
        short="2-Body",
        color=(150, 165, 190),
        tier=1,
        desc="Kepler orbit about one of the two bodies.",
    ),
    "cr3bp": dict(
        label="CR3BP",
        short="CR3BP",
        color=(245, 248, 255),
        tier=2,
        desc="Circular restricted three-body problem: both bodies on circles, no other body.",
    ),
    "er3bp": dict(
        label="ER3BP",
        short="ER3BP",
        color=(88, 208, 255),
        tier=3,
        desc="Elliptic restricted three-body problem: the two bodies on ellipses.",
    ),
    "bcr4bp": dict(
        label="BCR4BP",
        short="BCR4BP",
        color=(255, 198, 72),
        tier=4,
        desc="Bicircular problem: the CR3BP with a fourth body on a circle (the Sun, or Jupiter for the Sun's planets).",
    ),
    "de440": dict(
        label="DE440",
        short="DE440",
        color=(95, 232, 148),
        tier=6,
        desc="Point masses at their real positions, from the JPL ephemeris DE440.",
    ),
    "de440_hifi": dict(
        label="DE440 + J₂ + SRP",
        short="DE440+J2+SRP",
        color=(255, 112, 128),
        tier=7,
        desc="The same with the oblateness of the central body and sunlight pressure on a sphere.",
    ),
}

MODEL_ORDER = ("kepler", "cr3bp", "er3bp", "bcr4bp", "de440", "de440_hifi")

_EPHEM_CFG = {
    "earth-moon": dict(center="EARTH", bodies=("MOON", "SUN", "JUPITER"), j2=1.08262668e-3,
                       j2_radius=C.RADIUS["EARTH"]),
    "sun-earth": dict(center="SUN", bodies=("EARTH", "MOON", "JUPITER", "VENUS", "MARS"),
                      j2=0.0, j2_radius=C.RADIUS["SUN"]),
    "sun-mars": dict(center="SUN", bodies=("MARS", "JUPITER", "EARTH", "VENUS"),
                     j2=0.0, j2_radius=C.RADIUS["SUN"]),
    "sun-jupiter": dict(center="SUN", bodies=("JUPITER", "SATURN", "EARTH"),
                        j2=0.0, j2_radius=C.RADIUS["SUN"]),
    "sun-venus": dict(center="SUN", bodies=("VENUS", "EARTH", "JUPITER"),
                      j2=0.0, j2_radius=C.RADIUS["SUN"]),
}


@dataclass(frozen=True)
class MissionArchetype:
    name: str
    system: str
    description: str
    duration_days: float
    epoch_utc: str
    kepler_center: str           # "primary" or "secondary"
    default_models: tuple[str, ...]
    seed_kind: str               # "state", "halo", "lyapunov", "llo"
    seed_data: tuple


def _archetype_seed(arch: MissionArchetype) -> tuple[CR3BP, np.ndarray, float]:
    """Return ``(cr3bp_model, x0_syn_nondim, nominal_period_days)`` for an archetype."""
    m = CR3BP.system(arch.system)
    if arch.seed_kind == "state":
        x0 = np.asarray(arch.seed_data[:6], float)
        per_d = float(arch.seed_data[6]) * m.tstar / C.DAY if len(arch.seed_data) > 6 else arch.duration_days
        return m, x0, per_d
    if arch.seed_kind == "halo":
        L, branch, target_C = arch.seed_data
        ly = cr3bp.lyapunov_family(m, L, n=80)
        fam = cr3bp.halo_family(m, L, from_family=ly, branch=branch, n=50)
        po = fam.at_jacobi(float(target_C)) if target_C is not None else fam[min(18, len(fam) - 1)]
        return m, po.x0.copy(), float(po.period * m.tstar / C.DAY)
    if arch.seed_kind == "lyapunov":
        L, target_C = arch.seed_data
        fam = cr3bp.lyapunov_family(m, L, n=40)
        po = fam.at_jacobi(float(target_C))
        return m, po.x0.copy(), float(po.period * m.tstar / C.DAY)
    if arch.seed_kind == "llo":
        alt_km, inc_deg = float(arch.seed_data[0]), float(arch.seed_data[1])
        r2 = (C.RADIUS.get(m.primaries[1], 1737.4) + alt_km) / m.lstar
        v_circ_in = float(np.sqrt(m.mu / r2))
        inc = np.radians(inc_deg)
        # Circular orbit about secondary starting on +x side: inertial v = (0, v cos i, v sin i)
        # Rotating v = v_in - omega x (r - r_moon) = (0, v cos i - r2, v sin i)
        x0 = np.array([1.0 - m.mu + r2, 0.0, 0.0, 0.0, v_circ_in * np.cos(inc) - r2, v_circ_in * np.sin(inc)])
        per_d = 2.0 * np.pi * np.sqrt((r2 * m.lstar) ** 3 / C.GM[m.primaries[1]]) / C.DAY
        return m, x0, float(per_d)
    raise ValueError(f"unknown seed_kind {arch.seed_kind!r}")


MISSION_ARCHETYPES: dict[str, MissionArchetype] = {
    "Near-rectilinear halo orbit, L2 (9:2)": MissionArchetype(
        name="Near-rectilinear halo orbit, L2 (9:2)",
        system="earth-moon",
        description="Southern L2 near-rectilinear halo orbit in 9:2 resonance with the Sun (period 6.56 d, perilune radius "
                    "about 3,300 km), the orbit chosen for the Gateway station.",
        duration_days=19.7,
        epoch_utc="2028-10-01T00:00:00",
        kepler_center="secondary",
        default_models=("cr3bp", "er3bp", "bcr4bp", "de440", "de440_hifi"),
        seed_kind="state",
        seed_data=(1.0220215127358174, 0.0, -0.1820967615242405,
                   0.0, -0.1032563410627938, 0.0, 1.511111111111111),
    ),
    "Halo orbit, Earth–Moon L1": MissionArchetype(
        name="Halo orbit, Earth–Moon L1",
        system="earth-moon",
        description="Southern halo orbit about L1, C = 3.08, period about 12 days. It is unstable, so small "
                    "differences between the models grow quickly.",
        duration_days=16.0,
        epoch_utc="2028-10-01T00:00:00",
        kepler_center="secondary",
        default_models=("cr3bp", "er3bp", "bcr4bp", "de440"),
        seed_kind="halo",
        seed_data=("L1", "S", 3.08),
    ),
    "Lyapunov orbit, Earth–Moon L1": MissionArchetype(
        name="Lyapunov orbit, Earth–Moon L1",
        system="earth-moon",
        description="Planar orbit about L1 with C = 3.15. It is strongly unstable: the trajectories separate "
                    "along its unstable manifold.",
        duration_days=14.0,
        epoch_utc="2028-10-01T00:00:00",
        kepler_center="secondary",
        default_models=("cr3bp", "er3bp", "bcr4bp", "de440"),
        seed_kind="lyapunov",
        seed_data=("L1", 3.15),
    ),
    "(3,1) cycler, Earth–Moon": MissionArchetype(
        name="(3,1) cycler, Earth–Moon",
        system="earth-moon",
        description="Stable (3,1) cycler of Ross and Roberts-Tsoukkas (AAS 25-621, Table 3): C = 3.161784, period "
                    "64.3 days.",
        duration_days=32.0,
        epoch_utc="2028-10-01T00:00:00",
        kepler_center="primary",
        default_models=("cr3bp", "er3bp", "bcr4bp", "de440"),
        seed_kind="state",
        seed_data=(-0.7458709316, 0.0, 0.0, 0.0, -0.5736339020, 0.0, 14.7885),
    ),
    "Halo orbit, Sun–Mars L2": MissionArchetype(
        name="Halo orbit, Sun–Mars L2",
        system="sun-mars",
        description="The orbit of Mars has an eccentricity of 0.0934, so its distance from the Sun changes by ±21 "
                    "million km. The CR3BP leaves this out.",
        duration_days=140.0,
        epoch_utc="2028-10-01T00:00:00",
        kepler_center="secondary",
        default_models=("cr3bp", "er3bp", "bcr4bp", "de440"),
        seed_kind="halo",
        seed_data=("L2", "N", None),
    ),
    "Halo orbit, Jupiter–Europa L2": MissionArchetype(
        name="Halo orbit, Jupiter–Europa L2",
        system="jupiter-europa",
        description="Halo orbit about L2. Europa's orbit is nearly circular (eccentricity 0.0094) and the Sun is "
                    "far away, so the CR3BP does well.",
        duration_days=7.0,
        epoch_utc="2030-06-01T00:00:00",
        kepler_center="secondary",
        default_models=("kepler", "cr3bp", "er3bp", "bcr4bp"),
        seed_kind="halo",
        seed_data=("L2", "N", None),
    ),
    "Low lunar orbit, 150 km, polar": MissionArchetype(
        name="Low lunar orbit, 150 km, polar",
        system="earth-moon",
        description="Three days close to the Moon, where two bodies are already a good model.",
        duration_days=3.0,
        epoch_utc="2028-10-01T00:00:00",
        kepler_center="secondary",
        default_models=("kepler", "cr3bp", "er3bp", "bcr4bp", "de440", "de440_hifi"),
        seed_kind="llo",
        seed_data=(150.0, 90.0),
    ),
}


def get_archetype_seed(name: str) -> dict:
    """Return initial state and metadata for a named ``MISSION_ARCHETYPES`` preset."""
    arch = MISSION_ARCHETYPES[name]
    m, x0, per_d = _archetype_seed(arch)
    # Polish Ross (3,1) seed on the fly if needed so it is an exact periodic orbit
    if name.startswith("(3,1)"):
        try:
            from . import discovery as D
            # Search tightly near AAS 25-621 Table 3 C = 3.161784
            hits = D.find_cyclers(m, C=[3.1617841470], klass=(3, 1), n=1200, prograde=True, progress=lambda *_: None)
            if hits:
                best = min(hits, key=lambda o: abs(o.nu))
                x0 = best.state.copy()
                per_d = float(best.period_days)
        except Exception:  # noqa: BLE001
            pass
    return dict(
        archetype=arch,
        model=m,
        x0_syn=x0,
        period_days=per_d,
        jacobi=float(m.jacobi(x0)),
    )


# ------------------------------------------------------- epoch angle extraction
def epoch_angles(system: str, et: float) -> dict:
    """Extract instantaneous true anomaly ``nu0_rad`` of the secondary about the
    primary and instantaneous 4th-body synodic phase ``theta_s0_rad`` from DE440.
    Falls back cleanly to nominal analytical values if SPICE lacks the satellite."""
    m = CR3BP.system(system)
    p1, p2 = m.primaries
    e_nom = C.SYSTEM_ECCENTRICITY.get(system.lower(), 0.0)
    bcp = BCP.system(system)
    fb = bcp.fourth_body
    try:
        s12 = spice.state(p2, et, p1, "J2000")
        r, v = s12[:3], s12[3:6]
        mu_tot = C.GM[p1] + C.GM.get(p2 + "_BARYCENTER" if p1 == "SUN" else p2, C.GM[p2])
        rmag = float(np.linalg.norm(r))
        vmag2 = float(np.dot(v, v))
        evec = ((vmag2 - mu_tot / rmag) * r - float(np.dot(r, v)) * v) / mu_tot
        emag = float(np.linalg.norm(evec))
        if emag > 1e-7:
            cnu = float(np.clip(np.dot(evec, r) / (emag * rmag), -1.0, 1.0))
            nu0 = float(np.arccos(cnu))
            if float(np.dot(r, v)) < 0.0:
                nu0 = 2.0 * np.pi - nu0
        else:
            nu0 = 0.0
        # 4th-body synodic phase in instantaneous P1–P2 rotating frame
        basis = spice.synodic_basis(p1, p2, et, "J2000")
        r_fb = spice.position(fb, et, p1, "J2000") - m.mu * r
        r_fb_syn = basis["C"].T @ r_fb
        theta_s0 = float(np.arctan2(r_fb_syn[1], r_fb_syn[0])) % (2.0 * np.pi)
        return dict(nu0_rad=nu0, theta_s0_rad=theta_s0, e_osc=emag, l_km=float(basis["l"]),
                    from_spice=True, fourth_body=fb)
    except Exception:  # noqa: BLE001
        return dict(nu0_rad=0.0, theta_s0_rad=0.0, e_osc=e_nom, l_km=m.lstar,
                    from_spice=False, fourth_body=fb)


# -------------------------------------------- multiple-shooting in ER3BP / BCP
def _shoot_synodic_model(model, x_nodes: np.ndarray, t_nodes: np.ndarray, *,
                         max_iter: int = 12, tol: float = 1e-10) -> dict:
    """Minimum-norm multiple-shooting continuity corrector for any 6-state model
    (ER3BP in nu-space, BCR4BP in tau-space) with fixed node times ``t_nodes``."""
    K = len(x_nodes) - 1
    Z = x_nodes.astype(float).copy()  # (K+1, 6)
    res_hist = []
    converged = False
    for it in range(1, max_iter + 1):
        F = np.zeros(6 * K, float)
        DF = np.zeros((6 * K, 6 * (K + 1)), float)
        ok = True
        for k in range(K):
            sol = propagate(model, Z[k], float(t_nodes[k]), float(t_nodes[k + 1]),
                            stm=True, rtol=1e-11, atol=1e-11)
            if sol.status < 0 or sol.stm is None or not np.all(np.isfinite(sol.xf)):
                ok = False
                break
            F[6 * k: 6 * (k + 1)] = sol.xf - Z[k + 1]
            DF[6 * k: 6 * (k + 1), 6 * k: 6 * (k + 1)] = sol.stm
            DF[6 * k: 6 * (k + 1), 6 * (k + 1): 6 * (k + 2)] = -np.eye(6)
        if not ok:
            break
        rn = float(np.linalg.norm(F))
        res_hist.append(rn)
        if rn < tol:
            converged = True
            break
        # Minimum-norm update dZ = -DF^T (DF DF^T + lam I)^{-1} F
        G = DF @ DF.T
        reg = 1e-13 * max(1.0, float(np.trace(G)) / G.shape[0])
        try:
            y = np.linalg.solve(G + reg * np.eye(G.shape[0]), -F)
            dZ = (DF.T @ y).reshape(K + 1, 6)
        except np.linalg.LinAlgError:
            dZ = np.linalg.lstsq(DF, -F, rcond=None)[0].reshape(K + 1, 6)
        # Line-search damping if jump is very large
        step = 1.0
        max_d = float(np.max(np.abs(dZ)))
        if max_d > 0.15:
            step = 0.15 / max_d
        Z = Z + step * dZ
    return dict(nodes=Z, converged=converged, iterations=len(res_hist),
                residual=res_hist[-1] if res_hist else float("inf"))


def _sample_nodes(model, Z: np.ndarray, t_nodes: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
    """Propagate converged patch nodes onto a dense grid ``t_eval``."""
    out = np.empty((len(t_eval), 6), float)
    K = len(Z) - 1
    for k in range(K):
        t0, t1 = float(t_nodes[k]), float(t_nodes[k + 1])
        mask = (t_eval >= t0 - 1e-12) & (t_eval <= t1 + 1e-12) if k == K - 1 else (t_eval >= t0 - 1e-12) & (t_eval < t1 - 1e-12)
        idx = np.nonzero(mask)[0]
        if idx.size == 0:
            continue
        ts = np.clip(t_eval[idx], t0, t1)
        sol = propagate(model, Z[k], t0, float(ts[-1]), t_eval=ts, rtol=1e-11, atol=1e-11)
        out[idx] = sol.x
    return out


# ------------------------------------------------------ single-model runners
def _run_kepler(m: CR3BP, x0_syn: np.ndarray, tau_grid: np.ndarray, kepler_center: str = "secondary") -> np.ndarray:
    """Propagate pure 2-body Kepler about primary or secondary, returning synodic nondim states."""
    if kepler_center == "secondary":
        c = np.array([1.0 - m.mu, 0.0, 0.0])
        mu_k = m.mu
    else:
        c = np.array([-m.mu, 0.0, 0.0])
        mu_k = 1.0 - m.mu
    r0_rel = x0_syn[:3] - c
    # Inertial body-relative velocity at tau = 0 (frames coincide): v_in = v_rot + omega x r_rel
    v0_in = np.array([x0_syn[3] - r0_rel[1], x0_syn[4] + r0_rel[0], x0_syn[5]])
    tb = TwoBody(mu=mu_k, lstar=1.0, tstar=1.0)
    sol = propagate(tb, np.r_[r0_rel, v0_in], 0.0, float(tau_grid[-1]), t_eval=tau_grid, rtol=1e-12, atol=1e-12)
    X_in = sol.x
    co, si = np.cos(tau_grid), np.sin(tau_grid)
    rx = co * X_in[:, 0] + si * X_in[:, 1]
    ry = -si * X_in[:, 0] + co * X_in[:, 1]
    rz = X_in[:, 2]
    vx_in_rot = co * X_in[:, 3] + si * X_in[:, 4]
    vy_in_rot = -si * X_in[:, 3] + co * X_in[:, 4]
    vz = X_in[:, 5]
    # v_rot = R(tau) v_in - omega x r_rot
    vx = vx_in_rot + ry
    vy = vy_in_rot - rx
    return np.column_stack([rx + c[0], ry, rz, vx, vy, vz])


def _run_ephem(m: CR3BP, system: str, x0_syn: np.ndarray, tau_grid: np.ndarray, et0: float, *,
               hifi: bool = False, srp_am: float = 0.02, mode: str = "open_loop",
               cr3bp_ref: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Propagate (or multiple-shoot transition) in DE440 or DE440 + J2 + SRP."""
    from .shooting import ephemeris_to_synodic, transition_path

    cfg = _EPHEM_CFG.get(system.lower())
    if cfg is None:
        raise ValueError(f"DE440 ephemeris comparison requires a SPICE-covered system (not {system!r})")
    p1, p2 = m.primaries
    dur_days = float(tau_grid[-1] * m.tstar / C.DAY)
    j2 = cfg["j2"] if hifi else 0.0
    srp_k = float(1.3 * srp_am * C.SRP_FLUX_1AU) if hifi else 0.0
    meta = dict(converged=True, iterations=0, residual=0.0, transition_dv_ms=0.0)

    if mode == "transition" and cr3bp_ref is not None:
        n_seg = max(6, min(18, int(round(dur_days / 2.0)) + 2))
        idx_seg = np.linspace(0, len(tau_grid) - 1, n_seg + 1, dtype=int)
        segs = [(cr3bp_ref[idx_seg[k]], float(tau_grid[idx_seg[k]]), float(tau_grid[idx_seg[k + 1]]))
                for k in range(n_seg)]
        res = transition_path(m, segs, et0, bodies=cfg["bodies"], center=cfg["center"])
        if not res.converged:
            res = transition_path(m, segs, et0, bodies=cfg["bodies"], center=cfg["center"],
                                  homotopy=[0.0, 0.5, 1.0])
        eph = res.info["eph"]
        if hifi and (j2 > 0.0 or srp_k > 0.0):
            # Re-propagate transitioned initial states or re-run with J2/SRP
            eph_hi = EphemerisNBody(center=cfg["center"], bodies=cfg["bodies"], et_ref=et0,
                                    lstar=m.lstar, tstar=m.tstar, span=(-3.0, dur_days + 5.0),
                                    j2=j2, j2_radius=cfg["j2_radius"], srp_k=srp_k)
            eph_hi.ensure()
            eph_use = eph_hi
        else:
            eph_use = eph
        # Sample transitioned segments onto dense common time grid
        ts_all, xs_all = [], []
        for k in range(len(res.states)):
            t0k, t1k = float(res.epochs[k]), float(res.epochs[k] + res.durations[k])
            tk = np.linspace(t0k, t1k, max(16, len(tau_grid) // max(1, len(res.states)) + 2))
            sk = propagate(eph_use, res.states[k], t0k, t1k, t_eval=tk, rtol=1e-11, atol=1e-11)
            syn_k = ephemeris_to_synodic(eph_use, sk.x, sk.t, p1, p2)
            t_rel = (eph_use.et(sk.t) - et0) / m.tstar
            if k > 0:
                t_rel, syn_k = t_rel[1:], syn_k[1:]
            ts_all.append(t_rel)
            xs_all.append(syn_k)
        t_cat = np.concatenate(ts_all)
        x_cat = np.vstack(xs_all)
        x_interp = np.column_stack([np.interp(tau_grid, t_cat, x_cat[:, c]) for c in range(6)])
        dv_ms = float(np.sum(res.dv) * eph.vstar * 1e3)
        meta.update(converged=bool(res.converged), iterations=int(res.iterations),
                    residual=float(res.residuals[-1]) if res.residuals else 0.0,
                    transition_dv_ms=dv_ms)
        return x_interp, meta

    # Open-loop ballistic propagation from the exact initial physical synodic state
    eph = EphemerisNBody(center=cfg["center"], bodies=cfg["bodies"], et_ref=et0,
                         lstar=m.lstar, tstar=m.tstar, span=(-3.0, dur_days + 5.0),
                         j2=j2, j2_radius=cfg["j2_radius"], srp_k=srp_k)
    eph.ensure()
    x0_j2k = spice.synodic_to_inertial(x0_syn, et0, p1, p2, "J2000")
    # synodic_to_inertial returns state centered on p1 in J2000
    if cfg["center"].upper() != p1.upper():
        x0_j2k = x0_j2k + spice.state(p1, et0, cfg["center"], "J2000")
    x0_nd = eph.from_dim(x0_j2k)
    t_eval_eph = eph.tau(et0 + tau_grid * m.tstar)
    sol = propagate(eph, x0_nd, float(t_eval_eph[0]), float(t_eval_eph[-1]),
                    t_eval=t_eval_eph, rtol=1e-11, atol=1e-11)
    syn = ephemeris_to_synodic(eph, sol.x, sol.t, p1, p2)
    return syn, meta


# ------------------------------------------------------ main comparison API
def compare_models(
    system: str,
    x0_syn,
    duration_days: float,
    *,
    models: tuple[str, ...] = ("cr3bp", "er3bp", "bcr4bp", "de440"),
    epoch_utc: str = "2028-10-01T00:00:00",
    mode: str = "open_loop",
    sync_epoch: bool = True,
    e: float | None = None,
    nu0_deg: float = 0.0,
    theta_s0_deg: float = 0.0,
    eps_bcr4bp: float = 1.0,
    srp_am: float = 0.02,
    kepler_center: str = "secondary",
    reference: str = "cr3bp",
    n_samples: int = 360,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Compare any subset of dynamical models side-by-side on the same trajectory.

    Returns a dictionary containing:
      * ``t_days`` — common time vector [days]
      * ``model`` — baseline ``CR3BP`` instance
      * ``results`` — ordered dict keyed by model name with ``syn_lu`` (N,6),
        ``syn_km`` (N,6), ``dr_km`` (N,), ``dv_ms`` (N,), ``dC`` (N,),
        summary metrics and runtime [ms]
      * ``angles`` — resolved ``(nu0_deg, theta_s0_deg, e_used)``
    """
    log = progress or (lambda *_: None)
    sys_key = system.lower()
    m = CR3BP.system(sys_key)
    x0 = np.asarray(x0_syn, float)[:6]
    et0 = float(Epoch.parse(epoch_utc).et)
    ang = epoch_angles(sys_key, et0) if sync_epoch else dict(
        nu0_rad=np.radians(nu0_deg), theta_s0_rad=np.radians(theta_s0_deg),
        e_osc=C.SYSTEM_ECCENTRICITY.get(sys_key, 0.0), l_km=m.lstar,
        from_spice=False, fourth_body=BCP.system(sys_key).fourth_body,
    )
    e_use = C.SYSTEM_ECCENTRICITY.get(sys_key, 0.0) if e is None else float(e)
    nu0_rad = ang["nu0_rad"] if sync_epoch else float(np.radians(nu0_deg))
    th_s0_rad = ang["theta_s0_rad"] if sync_epoch else float(np.radians(theta_s0_deg))

    tau_end = float(duration_days) * C.DAY / m.tstar
    tau_grid = np.linspace(0.0, tau_end, int(max(40, n_samples)))
    t_days = tau_grid * m.tstar / C.DAY

    # Always compute CR3BP first as baseline / reference seed
    req_list = [k for k in MODEL_ORDER if k in models]
    if "cr3bp" not in req_list:
        req_list.insert(0, "cr3bp")

    t0_cr = time.perf_counter()
    sol_cr = propagate(m, x0, 0.0, tau_end, t_eval=tau_grid, rtol=1e-12, atol=1e-12)
    cr_ms = (time.perf_counter() - t0_cr) * 1e3
    X_cr = sol_cr.x

    raw: dict[str, dict] = {}
    raw["cr3bp"] = dict(syn_lu=X_cr, runtime_ms=cr_ms, converged=True, iterations=0,
                        residual=0.0, transition_dv_ms=0.0, error=None)

    n_patch = max(6, min(14, int(round(duration_days / 2.5)) + 2))
    idx_p = np.linspace(0, len(tau_grid) - 1, n_patch + 1, dtype=int)
    tau_nodes = tau_grid[idx_p]
    x_nodes_cr = X_cr[idx_p]

    for key in req_list:
        if key == "cr3bp":
            continue
        log(f"Model fidelity: running {MODEL_META[key]['label']} ({mode})…")
        ts0 = time.perf_counter()
        try:
            if key == "kepler":
                X = _run_kepler(m, x0, tau_grid, kepler_center=kepler_center)
                meta = dict(converged=True, iterations=0, residual=0.0, transition_dv_ms=0.0)
            elif key == "er3bp":
                er = ER3BP.system(sys_key, e=e_use, nu0=nu0_rad)
                nu_grid = er.time_to_nu(tau_grid, nu0=nu0_rad)
                if mode == "transition":
                    nu_nodes = er.time_to_nu(tau_nodes, nu0=nu0_rad)
                    # Instantaneous pulsating–rotating coordinates (xi, dxi/dnu) match
                    # spice.synodic_to_inertial / ephemeris_to_synodic identically!
                    sh = _shoot_synodic_model(er, x_nodes_cr.copy(), nu_nodes)
                    if not sh["converged"] and e_use > 0.01:
                        er_half = ER3BP.system(sys_key, e=0.5 * e_use, nu0=nu0_rad)
                        nu_h = er_half.time_to_nu(tau_nodes, nu0=nu0_rad)
                        sh1 = _shoot_synodic_model(er_half, x_nodes_cr.copy(), nu_h)
                        if sh1["converged"]:
                            sh = _shoot_synodic_model(er, sh1["nodes"], nu_nodes)
                    X = _sample_nodes(er, sh["nodes"], nu_nodes, nu_grid)
                    meta = dict(converged=sh["converged"], iterations=sh["iterations"],
                                residual=sh["residual"], transition_dv_ms=0.0)
                else:
                    sol = propagate(er, x0, float(nu_grid[0]), float(nu_grid[-1]),
                                    t_eval=nu_grid, rtol=1e-12, atol=1e-12)
                    X = sol.x
                    meta = dict(converged=True, iterations=0, residual=0.0, transition_dv_ms=0.0)
            elif key == "bcr4bp":
                bcp = BCP.system(sys_key, theta_s0=th_s0_rad, eps=eps_bcr4bp)
                if mode == "transition":
                    sh = _shoot_synodic_model(bcp, x_nodes_cr, tau_nodes)
                    if not sh["converged"] and eps_bcr4bp > 0.2:
                        bcp_h = BCP.system(sys_key, theta_s0=th_s0_rad, eps=0.5 * eps_bcr4bp)
                        sh1 = _shoot_synodic_model(bcp_h, x_nodes_cr, tau_nodes)
                        if sh1["converged"]:
                            sh = _shoot_synodic_model(bcp, sh1["nodes"], tau_nodes)
                    X = _sample_nodes(bcp, sh["nodes"], tau_nodes, tau_grid)
                    meta = dict(converged=sh["converged"], iterations=sh["iterations"],
                                residual=sh["residual"], transition_dv_ms=0.0)
                else:
                    sol = propagate(bcp, x0, 0.0, tau_end, t_eval=tau_grid, rtol=1e-12, atol=1e-12)
                    X = sol.x
                    meta = dict(converged=True, iterations=0, residual=0.0, transition_dv_ms=0.0)
            elif key in ("de440", "de440_hifi"):
                X, meta = _run_ephem(m, sys_key, x0, tau_grid, et0, hifi=(key == "de440_hifi"),
                                     srp_am=srp_am, mode=mode, cr3bp_ref=X_cr)
            else:
                continue
            raw[key] = dict(syn_lu=X, runtime_ms=(time.perf_counter() - ts0) * 1e3, error=None, **meta)
        except Exception as exc:  # noqa: BLE001
            raw[key] = dict(syn_lu=None, runtime_ms=(time.perf_counter() - ts0) * 1e3,
                            converged=False, iterations=0, residual=float("inf"),
                            transition_dv_ms=0.0, error=str(exc))

    # Choose reference curve for divergence comparison
    ref_key = reference if (reference in raw and raw[reference]["syn_lu"] is not None) else "cr3bp"
    X_ref = raw[ref_key]["syn_lu"]

    r1_km = C.RADIUS.get(m.primaries[0], 0.0)
    r2_km = C.RADIUS.get(m.primaries[1], 0.0)
    p1_lu = np.array([-m.mu, 0.0, 0.0])
    p2_lu = np.array([1.0 - m.mu, 0.0, 0.0])

    results: dict[str, dict] = {}
    for key in req_list:
        rec = raw[key]
        info = MODEL_META[key]
        if rec["syn_lu"] is None:
            results[key] = dict(key=key, label=info["label"], short=info["short"], color=info["color"],
                                ok=False, error=rec["error"], runtime_ms=rec["runtime_ms"])
            continue
        X = rec["syn_lu"]
        X_km = m.to_dim(X)
        dr_km = np.linalg.norm(X[:, :3] - X_ref[:, :3], axis=1) * m.lstar
        dv_ms = np.linalg.norm(X[:, 3:6] - X_ref[:, 3:6], axis=1) * m.vstar * 1e3
        Cj = np.asarray(m.jacobi(X), float)
        dC = Cj - Cj[0]
        alt1_km = np.linalg.norm(X[:, :3] - p1_lu, axis=1) * m.lstar - r1_km
        alt2_km = np.linalg.norm(X[:, :3] - p2_lu, axis=1) * m.lstar - r2_km
        max_dr = float(np.nanmax(dr_km))
        end_dr = float(dr_km[-1])
        max_dv = float(np.nanmax(dv_ms))
        max_dC = float(np.nanmax(np.abs(dC)))
        min_a1 = float(np.nanmin(alt1_km))
        min_a2 = float(np.nanmin(alt2_km))
        tr_dv = float(rec["transition_dv_ms"])
        results[key] = dict(
            key=key, label=info["label"], short=info["short"], color=info["color"],
            ok=True, error=None, syn_lu=X, syn_km=X_km,
            dr_km=dr_km, dv_ms=dv_ms, C=Cj, dC=dC,
            max_dr_km=max_dr, end_dr_km=end_dr, max_dv_ms=max_dv, max_dC=max_dC,
            min_alt1_km=min_a1, min_alt2_km=min_a2,
            converged=bool(rec["converged"]), iterations=int(rec["iterations"]),
            residual=float(rec["residual"]), transition_dv_ms=tr_dv,
            runtime_ms=float(rec["runtime_ms"]),
        )

    return dict(
        system=sys_key,
        model=m,
        mode=mode,
        reference=ref_key,
        epoch_utc=epoch_utc,
        duration_days=float(duration_days),
        t_days=t_days,
        tau_grid=tau_grid,
        results=results,
        angles=dict(e_used=e_use, nu0_deg=float(np.degrees(nu0_rad)),
                    theta_s0_deg=float(np.degrees(th_s0_rad)),
                    from_spice=bool(ang.get("from_spice", False)),
                    fourth_body=ang.get("fourth_body", "SUN")),
    )


# --------------------------------------------------- phase & homotopy sweep
def sweep_model_parameter(
    system: str,
    x0_syn,
    duration_days: float,
    *,
    sweep_kind: str = "nu0",
    n_points: int = 19,
    e: float | None = None,
    nu0_deg: float = 0.0,
    theta_s0_deg: float = 0.0,
    eps_bcr4bp: float = 1.0,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Sweep an ER3BP or BCR4BP phase/homotopy parameter and quantify divergence
    against the baseline CR3BP trajectory.

    ``sweep_kind``:
      * ``"nu0"``      — ER3BP initial true anomaly ν₀ ∈ [0°, 360°]
      * ``"e"``        — ER3BP eccentricity homotopy e ∈ [0, max(1.5·e_sys, 0.10)]
      * ``"theta_s0"`` — BCR4BP 4th-body initial phase θ_S0 ∈ [0°, 360°]
      * ``"eps"``      — BCR4BP 4th-body mass homotopy ε ∈ [0, 1]
    """
    log = progress or (lambda *_: None)
    sys_key = system.lower()
    m = CR3BP.system(sys_key)
    x0 = np.asarray(x0_syn, float)[:6]
    e_nom = C.SYSTEM_ECCENTRICITY.get(sys_key, 0.05) if e is None else float(e)
    tau_end = float(duration_days) * C.DAY / m.tstar
    tau_grid = np.linspace(0.0, tau_end, 220)
    X_cr = propagate(m, x0, 0.0, tau_end, t_eval=tau_grid, rtol=1e-11, atol=1e-11).x
    r2_km = C.RADIUS.get(m.primaries[1], 0.0)
    p2_lu = np.array([1.0 - m.mu, 0.0, 0.0])

    n = int(max(5, n_points))
    if sweep_kind == "nu0":
        vals = np.linspace(0.0, 360.0, n)
        xlabel = f"true anomaly at the start [deg]"
        title = f"Distance from the CR3BP trajectory, ER3BP ({m.primaries[0].title()}–{m.primaries[1].title()})"
    elif sweep_kind == "e":
        e_hi = max(1.5 * max(e_nom, 0.02), 0.10)
        vals = np.linspace(0.0, e_hi, n)
        xlabel = f"eccentricity (real value {e_nom:.4f})"
        title = f"Distance from the CR3BP trajectory, ER3BP ({m.primaries[0].title()}–{m.primaries[1].title()})"
    elif sweep_kind == "theta_s0":
        vals = np.linspace(0.0, 360.0, n)
        fb = BCP.system(sys_key).fourth_body.title()
        xlabel = f"{fb} angle at the start [deg]"
        title = f"Distance from the CR3BP trajectory, BCR4BP ({m.primaries[0].title()}–{m.primaries[1].title()})"
    elif sweep_kind == "eps":
        vals = np.linspace(0.0, 1.0, n)
        fb = BCP.system(sys_key).fourth_body.title()
        xlabel = f"fraction of the mass of {fb}"
        title = f"Distance from the CR3BP trajectory, BCR4BP ({m.primaries[0].title()}–{m.primaries[1].title()})"
    else:
        raise ValueError(f"unknown sweep_kind {sweep_kind!r}")

    max_dr = np.full(n, np.nan)
    end_dr = np.full(n, np.nan)
    min_alt2 = np.full(n, np.nan)
    max_dC = np.full(n, np.nan)
    sample_curves = []

    for i, v in enumerate(vals):
        log(f"Sweep {sweep_kind}: {i + 1}/{n} ({v:.3g})")
        if sweep_kind in ("nu0", "e"):
            er = ER3BP.system(sys_key, e=float(v) if sweep_kind == "e" else e_nom,
                              nu0=np.radians(float(v)) if sweep_kind == "nu0" else np.radians(nu0_deg))
            nu_g = er.time_to_nu(tau_grid, nu0=er.nu0)
            sol = propagate(er, x0, float(nu_g[0]), float(nu_g[-1]), t_eval=nu_g, rtol=1e-11, atol=1e-11)
            X = sol.x
        else:
            bcp = BCP.system(sys_key,
                             theta_s0=np.radians(float(v)) if sweep_kind == "theta_s0" else np.radians(theta_s0_deg),
                             eps=float(v) if sweep_kind == "eps" else eps_bcr4bp)
            sol = propagate(bcp, x0, 0.0, tau_end, t_eval=tau_grid, rtol=1e-11, atol=1e-11)
            X = sol.x
        dr = np.linalg.norm(X[:, :3] - X_cr[:, :3], axis=1) * m.lstar
        Cj = np.asarray(m.jacobi(X), float)
        a2 = np.linalg.norm(X[:, :3] - p2_lu, axis=1) * m.lstar - r2_km
        max_dr[i] = float(np.nanmax(dr))
        end_dr[i] = float(dr[-1])
        min_alt2[i] = float(np.nanmin(a2))
        max_dC[i] = float(np.nanmax(np.abs(Cj - Cj[0])))
        if i in (0, n // 4, n // 2, (3 * n) // 4, n - 1):
            sample_curves.append((float(v), X[:, :3] * m.lstar))

    return dict(
        sweep_kind=sweep_kind,
        title=title,
        xlabel=xlabel,
        values=vals,
        max_drift_km=max_dr,
        end_drift_km=end_dr,
        min_alt2_km=min_alt2,
        max_dC=max_dC,
        nominal_e=e_nom,
        sample_curves=sample_curves,
    )
