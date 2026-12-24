"""Earth-Moon cycler trajectories: p:q resonant periodic orbits in the
CR3BP, loaded from the JPL Three-Body Periodic Orbits catalogue and
characterised for mission design.

A **p:q resonant cycler** is a periodic orbit in the rotating frame
whose inertial-frame orbital period satisfies ``p T_SC = q T_Moon``:
the spacecraft completes ``p`` revolutions per ``q`` lunar periods and
the rotating-frame period is ``q T_Moon``. These families are populated
by Earth-centred ellipses whose encounters with the Moon maintain the
resonance ballistically.

Entry points:

* ``list_resonances()`` — (p, q) pairs served by the JPL catalogue.
* ``cycler_family(model, p, q, every=1)`` — ``cr3bp.OrbitFamily`` loaded
  from the catalogue (uses the existing ``cr3bp.from_catalogue``).
* ``characterise(po)`` — periapses to Earth and the Moon within one
  period: altitude, body-relative speed, time of each pass. Cyclers
  are judged by their lunar flyby altitudes (ballistic cycler if the
  lowest perilune falls inside, say, 2 lunar radii while perigee stays
  above the Earth's surface).
* ``search(model, requirements, resonances=None, every=50)`` — scan
  catalogue members and return a list sorted by match score; each
  entry has the characterised flybys. See ``CyclerRequirements``.

Reference families on the JPL server (rows × period range in TU):
  resonant 1:1, 2:1, 3:1, 3:2, 1:2, 2:3, 1:3, 1:4, 4:1 and more.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from . import cr3bp
from .models import CR3BP

R_EARTH = 6378.137                                     # km, equatorial
R_MOON = 1737.4                                        # km, mean


# JPL "branch" code is "pq" with p, q single digits; expose only sensible ones.
_RESONANCES: list[tuple[int, int]] = [(1, 1), (2, 1), (3, 1), (4, 1),
                                      (1, 2), (3, 2), (5, 2),
                                      (1, 3), (2, 3), (4, 3),
                                      (1, 4), (3, 4)]


def list_resonances() -> list[tuple[int, int]]:
    """(p, q) pairs expected on the JPL catalogue (one Earth-Moon branch each)."""
    return list(_RESONANCES)


def _branch(p: int, q: int) -> str:
    if not (0 < p < 10 and 0 < q < 10):
        raise ValueError(f"only single-digit p, q supported by JPL: got {p}:{q}")
    return f"{p}{q}"


def cycler_family(model: CR3BP, p: int, q: int, every: int = 50) -> cr3bp.OrbitFamily:
    """JPL catalogue p:q resonant family, subsampled by ``every``.

    The returned ``OrbitFamily`` keeps the catalogue state, period and
    stability on each member's ``.catalogue`` dict."""
    first, second = model.primaries
    if (first.upper(), second.upper()) != ("EARTH", "MOON"):
        raise ValueError("cyclers: only the earth-moon CR3BP is supported")
    fam = cr3bp.from_catalogue(model, sys="earth-moon", family="resonant",
                               branch=_branch(p, q), every=every)
    fam.name = f"Earth-Moon {p}:{q} resonant cycler"
    return fam


def _periapses(po: cr3bp.PeriodicOrbit, centre: np.ndarray, R_km: float,
               *, n: int = 4000) -> list[dict]:
    """Local minima of the distance to the given centre in one period.
    Each entry is ``{et_frac, r_km, altitude_km, speed_rel_kms, state_rot}``."""
    model = po.model
    sol = po.states(n)
    x = sol.x
    d = np.linalg.norm(x[:, :3] - centre, axis=1)
    out = []
    for i in range(1, len(d) - 1):
        if d[i] <= d[i - 1] and d[i] <= d[i + 1]:
            a = d[i - 1] - 2.0 * d[i] + d[i + 1]
            s = 0.5 * (d[i - 1] - d[i + 1]) / a if abs(a) > 1e-12 else 0.0
            r_km = float((d[i] - 0.25 * (d[i - 1] - d[i + 1]) * s) * model.lstar)
            # Exact inertial body-relative velocity: v_in_rel = v_rot + omega x (r - r_body), omega = (0, 0, 1)
            dr = x[i, :3] - centre
            v_rot_rel = x[i, 3:6]
            v_in_rel = np.array([v_rot_rel[0] - dr[1], v_rot_rel[1] + dr[0], v_rot_rel[2]])
            v = float(np.linalg.norm(v_in_rel) * model.vstar)
            v_rot_kms = float(np.linalg.norm(v_rot_rel) * model.vstar)
            out.append(dict(et_frac=float(sol.t[i] / po.period), r_km=r_km,
                            altitude_km=r_km - R_km, speed_rel_kms=v,
                            speed_rot_kms=v_rot_kms, state_rot=x[i].tolist()))
    out.sort(key=lambda q: q["altitude_km"])
    return out


def characterise(po: cr3bp.PeriodicOrbit, *, n_samples: int = 4000) -> dict:
    """Perigees to Earth and perilunes to the Moon within one period."""
    m = po.model
    L = m.lstar
    perigees = _periapses(po, np.array([-m.mu, 0.0, 0.0]), R_EARTH, n=n_samples)
    perilunes = _periapses(po, np.array([1.0 - m.mu, 0.0, 0.0]), R_MOON, n=n_samples)
    return dict(family=po.family, period_days=po.period * m.tstar / 86400.0,
                jacobi=po.jacobi, stability=po.stability,
                closure_km=float(po.periodicity_error() * L),
                perigees=perigees, perilunes=perilunes,
                lowest_perigee_km=(min(r["altitude_km"] for r in perigees) if perigees else float("nan")),
                lowest_perilune_km=(min(r["altitude_km"] for r in perilunes) if perilunes else float("nan")))


@dataclass
class CyclerRequirements:
    """Filter and ranking criteria for ``search``.

    * ``perigee_alt_km`` — (lo, hi) acceptance band for the minimum
      perigee of the member. Members outside the band are rejected.
    * ``perilune_alt_km`` — (lo, hi) acceptance band for the minimum
      perilune. Use (lo=0, hi=2e4) for a "ballistic cycler": the lowest
      lunar pass is between the surface and 20,000 km.
    * ``period_days`` — (lo, hi) acceptance band on rotating-frame period.
    * ``max_stability`` — reject if the stability index exceeds this.
    * ``weights`` — ``{"perilune": 1.0, "perigee": 0.0, "stability": 0.1}``
      form a linear score (lower is better): perilune miss relative to
      its target mid-band, perigee miss, log10(stability).
    """
    perigee_alt_km: tuple[float, float] = (200.0, 50000.0)
    perilune_alt_km: tuple[float, float] = (0.0, 20000.0)
    period_days: tuple[float, float] = (0.0, 365.0)
    max_stability: float = 1e6
    weights: dict = field(default_factory=lambda: {"perilune": 1.0, "perigee": 0.0,
                                                   "stability": 0.1})


def _score(c: dict, req: CyclerRequirements) -> float:
    def miss(x, lo, hi):
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        if half <= 0:
            return abs(x - mid)
        return max(0.0, abs(x - mid) - half)
    w = req.weights
    s = (w.get("perilune", 1.0) * miss(c["lowest_perilune_km"], *req.perilune_alt_km)
         + w.get("perigee", 0.0) * miss(c["lowest_perigee_km"], *req.perigee_alt_km)
         + w.get("stability", 0.1) * np.log10(max(c["stability"], 1.0)))
    return float(s)


def search(model: CR3BP, req: CyclerRequirements,
           resonances: Iterable[tuple[int, int]] | None = None,
           every: int = 100, limit: int = 20,
           progress=None) -> list[dict]:
    """Scan JPL resonant families and return the members that match the
    requirements, ranked by ``_score`` (lower is better).

    ``resonances`` defaults to ``list_resonances()``. ``every`` subsamples
    each family to keep the scan tractable (there are ~2k–20k members per
    branch). ``limit`` is the number of results kept."""
    reqs = resonances if resonances is not None else _RESONANCES
    out: list[dict] = []
    for p, q in reqs:
        if progress:
            progress(f"loading Earth-Moon {p}:{q} resonant (every {every})")
        try:
            fam = cycler_family(model, p, q, every=every)
        except Exception as exc:  # noqa: BLE001
            if progress:
                progress(f"  skipped {p}:{q}: {exc}")
            continue
        for i, po in enumerate(fam.orbits):
            c = characterise(po)
            # Hard filters first.
            if not (req.period_days[0] <= c["period_days"] <= req.period_days[1]):
                continue
            if not (req.perigee_alt_km[0] <= c["lowest_perigee_km"] <= req.perigee_alt_km[1]):
                continue
            if not (req.perilune_alt_km[0] <= c["lowest_perilune_km"] <= req.perilune_alt_km[1]):
                continue
            if c["stability"] > req.max_stability:
                continue
            c["p"], c["q"], c["index"] = p, q, i * every
            c["orbit"] = po
            c["score"] = _score(c, req)
            out.append(c)
    out.sort(key=lambda r: r["score"])
    return out[:limit]


# -------------------------------------- Interplanetary cyclers & break-even
INTERPLANETARY_CYCLERS = {
    "aldrin": dict(
        label="Aldrin Earth–Mars Cycler", origin="EARTH", destination="MARS",
        n_synodic=1, transit_out_days=146.0, transit_in_days=634.0,
        a_au=1.66, e=0.39, vinf_origin_kms=5.65, vinf_dest_kms=6.55,
        fleet_recommended=2,
        note="Classic 1-synodic-period (2.135 yr) ballistic cycler with Earth gravity assist; fast 146 d leg.",
    ),
    "s1l1": dict(
        label="S1L1 (McConaghy–Longuski) Earth–Mars", origin="EARTH", destination="MARS",
        n_synodic=2, transit_out_days=165.0, transit_in_days=285.0,
        a_au=1.59, e=0.37, vinf_origin_kms=4.60, vinf_dest_kms=5.80,
        fleet_recommended=2,
        note="2-synodic (4.27 yr) cycler trading cadence for lower encounter v∞ at both Earth and Mars.",
    ),
    "visit1": dict(
        label="VISIT-1 Low-v∞ Earth–Mars Cycler", origin="EARTH", destination="MARS",
        n_synodic=2, transit_out_days=210.0, transit_in_days=260.0,
        a_au=1.31, e=0.24, vinf_origin_kms=2.95, vinf_dest_kms=3.70,
        fleet_recommended=3,
        note="Very low encounter v∞ (~3 km/s) minimizing taxi Δv; longer 15-yr repeat requires 3 vehicles.",
    ),
    "visit2": dict(
        label="VISIT-2 Earth–Mars Cycler", origin="EARTH", destination="MARS",
        n_synodic=2, transit_out_days=200.0, transit_in_days=240.0,
        a_au=1.35, e=0.26, vinf_origin_kms=3.20, vinf_dest_kms=3.95,
        fleet_recommended=3,
        note="Low-v∞ resonant Earth–Mars cycler family (3:2 Earth, 4:5 Mars).",
    ),
    "earth-venus-1": dict(
        label="Earth–Venus 1-Synodic Cycler", origin="EARTH", destination="VENUS",
        n_synodic=1, transit_out_days=145.0, transit_in_days=439.0,
        a_au=0.86, e=0.18, vinf_origin_kms=3.10, vinf_dest_kms=3.40,
        fleet_recommended=2,
        note="1.60 yr synodic cycler linking Earth and Venus cloud-top habitats.",
    ),
}


def taxi_dv_kms(body: str, alt_km: float, vinf_kms: float) -> float:
    """Hyperbolic escape/capture taxi Δv [km/s] from circular parking orbit at ``alt_km``."""
    from . import bodies as B
    bd = B.get(body)
    rp = bd.radius + alt_km
    vc = np.sqrt(bd.gm / rp)
    vp = np.sqrt(vinf_kms * vinf_kms + 2.0 * bd.gm / rp)
    return float(max(0.0, vp - vc))


def interplanetary_cycler(kind: str = "aldrin", *, dep_utc: str = "2028-10-01T00:00:00",
                          h_origin_km: float = 200.0, h_dest_km: float = 400.0) -> dict:
    """Characterize an interplanetary cycler with Lambert-checked transit geometry,
    synodic cadence, encounter v∞, and hyperbolic taxi Δv."""
    from . import _kernels as K, bodies as B, constants as C
    from .mga import jpl_lp_state
    from .time import Epoch

    key = kind.lower()
    if key not in INTERPLANETARY_CYCLERS:
        raise KeyError(f"unknown cycler {kind!r}; known: {sorted(INTERPLANETARY_CYCLERS)}")
    spec = INTERPLANETARY_CYCLERS[key]
    o, d = spec["origin"], spec["destination"]
    bo, bd = B.get(o), B.get(d)
    T_syn = abs(1.0 / (1.0 / bo.year_days - 1.0 / bd.year_days))
    cadence_d = spec["n_synodic"] * T_syn

    # Compute Lambert leg from dep_utc over nominal outbound transit for visual trajectory
    et0 = Epoch.parse(dep_utc).et
    mjd0 = et0 / C.DAY + 0.5
    tof_d = spec["transit_out_days"]
    r1, v1p = jpl_lp_state(o, mjd0)
    r2, v2p = jpl_lp_state(d, mjd0 + tof_d)
    v1a, v2a, nsol, _ = K.md_lambert(r1, r2, tof_d * C.DAY, C.GM["SUN"], 0, 0)
    vinf_o = float(np.linalg.norm(v1a[:, 0] - v1p)) if nsol >= 1 else spec["vinf_origin_kms"]
    vinf_d = float(np.linalg.norm(v2a[:, 0] - v2p)) if nsol >= 1 else spec["vinf_dest_kms"]
    # Also compute idealized cycler ellipse orbit for plotting
    a_km = spec["a_au"] * C.AU
    e = spec["e"]
    nus = np.linspace(0.0, 2.0 * np.pi, 360)
    rs = a_km * (1.0 - e * e) / (1.0 + e * np.cos(nus))
    xy_au = np.column_stack([rs * np.cos(nus), rs * np.sin(nus)]) / C.AU

    return dict(
        kind=key, label=spec["label"], origin=o, destination=d,
        synodic_period_days=float(T_syn), cadence_days=float(cadence_d),
        cadence_years=float(cadence_d / 365.25),
        transit_out_days=tof_d, transit_in_days=spec["transit_in_days"],
        vinf_origin_nom_kms=spec["vinf_origin_kms"], vinf_dest_nom_kms=spec["vinf_dest_kms"],
        vinf_origin_epoch_kms=vinf_o, vinf_dest_epoch_kms=vinf_d,
        taxi_dv_origin_kms=taxi_dv_kms(o, h_origin_km, spec["vinf_origin_kms"]),
        taxi_dv_dest_kms=taxi_dv_kms(d, h_dest_km, spec["vinf_dest_kms"]),
        fleet_recommended=spec["fleet_recommended"],
        xy_au=xy_au, a_au=spec["a_au"], e=e, note=spec["note"],
    )


def fleet_and_breakeven(
    cycler_info: dict,
    *,
    habitat_mass_t: float = 30.0,
    taxi_mass_t: float = 10.0,
    isp_s: float = 380.0,
    n_missions: int = 8,
    disposable_dv_kms: float = 3.8,
    sk_dv_kms_per_cycle: float = 0.08,
) -> dict:
    """Compare cumulative IMLEO of a reusable cycler fleet vs disposable transit habitats."""
    veff = isp_s * 9.80665e-3
    fleet = int(cycler_info["fleet_recommended"])
    dv_inj = cycler_info["taxi_dv_origin_kms"]
    # Initial one-time IMLEO to place `fleet` habitats onto the cycler
    imleo_setup = fleet * habitat_mass_t * float(np.exp(dv_inj / veff))
    # Per round-trip mission: launch outbound taxi + inbound taxi rendezvous + habitat SK
    imleo_per_taxi = taxi_mass_t * float(np.exp(dv_inj / veff))
    imleo_sk = fleet * habitat_mass_t * (float(np.exp(sk_dv_kms_per_cycle / veff)) - 1.0)
    imleo_cyc_step = 2.0 * imleo_per_taxi + imleo_sk
    # Disposable mission: launch habitat + crew capsule (habitat + taxi) on every outbound & inbound
    imleo_disp_step = (habitat_mass_t + taxi_mass_t) * float(np.exp(disposable_dv_kms / veff))

    ns = np.arange(1, n_missions + 1)
    cum_cyc = imleo_setup + ns * imleo_cyc_step
    cum_disp = ns * imleo_disp_step
    be = next((int(n) for n, cc, cd in zip(ns, cum_cyc, cum_disp) if cc <= cd), None)
    return dict(
        missions=ns.tolist(), cumulative_cycler_t=cum_cyc.tolist(),
        cumulative_disposable_t=cum_disp.tolist(),
        setup_imleo_t=float(imleo_setup),
        cycler_per_mission_t=float(imleo_cyc_step),
        disposable_per_mission_t=float(imleo_disp_step),
        breakeven_mission=be,
    )
