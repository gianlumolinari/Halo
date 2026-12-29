"""Reconstruct approximate moon flybys from the bundled mission timelines.

Use the recorded closest approach speed and altitude, not the altitude of the
nearest graphics sample. Directions are derived from interpolation, so these
estimates must not be used for targeting.
"""
import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from . import tours
from .mga import bplane
from .mission_kernels import load_mission_kernel

MISSIONS = {"juice": "JUICE", "europa_clipper": "Europa Clipper", "galileo": "Galileo",
            "cassini": "Cassini–Huygens"}


def unit(x):
    return x / np.linalg.norm(x)


def elements(mu, r, v):
    energy = v @ v / 2 - mu / np.linalg.norm(r)
    if not energy < 0:
        return (np.nan,) * 3
    a = -mu / (2 * energy)
    e = np.sqrt(max(0., 1 - np.linalg.norm(np.cross(r, v))**2 / (mu*a)))
    return 2*np.pi*np.sqrt(a**3/mu), a*(1-e), a*(1+e)


def extract(key, hours=24):
    if key == "crema":
        import json
        from pathlib import Path
        data = json.loads((Path(__file__).parent/"data"/"crema_encounters.json").read_text())
        rows = [{k: (np.nan if v is None else v) for k,v in row.items()} for row in data[str(hours)]]
        return tours.MoonSystem.system("Jupiter"), load_mission_kernel("juice").phases[1], rows
    bundle = load_mission_kernel(key)
    phase = next(p for p in bundle.phases if p.central_body in ("jupiter", "saturn") and p.events)
    system = tours.MoonSystem.system(phase.central_body)
    path = CubicHermiteSpline(phase.ets, phase.sc_r_km, phase.sc_v_km_s, extrapolate=False)
    moons = {m: CubicSpline(phase.ets, r, extrapolate=False) for m, r in phase.bodies_r_km.items()}
    rows = []
    for idx, event in enumerate(phase.events):
        name, t = event["body"].lower(), event["et"]
        if name not in moons or name.upper() not in system.names():
            continue
        m = system[name.upper()]
        from scipy.optimize import minimize_scalar
        # Refine the angular geometry in the sampled trajectory, retaining
        # event speed and altitude from the mission file.
        dt = minimize_scalar(lambda d: np.linalg.norm(path(t+d)-moons[name](t+d)),
                             bounds=(max(-900,phase.ets[0]-t),min(900,phase.ets[-1]-t)),method="bounded").x
        t += dt
        rm, vm = moons[name](t), moons[name](t, 1)
        radial, normal = unit(rm), unit(np.cross(rm, vm))
        transverse = np.cross(normal, radial)
        offset = hours*3600
        ref, rp, ra = elements(system.gm, path(t+offset), path(t+offset, 1))
        a = event["alt_km"]
        speed2 = event["v_rel_km_s"]**2 - 2*m.gm/(a+m.radius)
        row = dict(event=idx, utc=event["utc"], et=t, moon=m.name, altitude=a,
                   period_spk=ref, rp=rp, ra=ra, moon_period=m.period, period_patched=np.nan,
                   vinf=np.nan, turn=np.nan, pump_in=np.nan, crank_in=np.nan, pump_out=np.nan,
                   crank_out=np.nan, BT=np.nan, BR=np.nan, residual=np.nan)
        rows.append(row)
        if speed2 <= 0:
            continue
        speed = np.sqrt(speed2)
        r = unit(path(t)-rm)
        v = path(t, 1)-vm
        q = unit(v-r*(v@r))
        s = 1/(1+(a+m.radius)*speed2/m.gm)
        incoming, outgoing = [np.sqrt(1-s*s)*q + sign*s*r for sign in (1, -1)]
        b = bplane(speed*incoming, speed*outgoing, m.gm, normal)
        patched = elements(system.gm, rm, vm+speed*outgoing)[0]
        row.update(vinf=speed, turn=b["turn_deg"], BT=b["BT"], BR=b["BR"],
                   period_patched=patched, residual=100*(patched/ref-1))
        for label, d in (("in", incoming), ("out", outgoing)):
            row["pump_"+label] = np.degrees(np.arccos(np.clip(d@transverse, -1, 1)))
            row["crank_"+label] = np.degrees(np.arctan2(d@normal, d@radial))
            row["asym_"+label] = d*speed
    rows = tours.classify_legs(rows)
    for row in rows:
        if row["leg"].endswith(":0"):
            row["leg"] = "unresolved"
    return system, phase, rows


def reachable(system, row, altitude):
    """Fixed incoming crank. Return a tree of feasible one- and two-hop resonances."""
    moon, speed = system[row["moon"]], row["vinf"]
    if not np.isfinite(speed):
        return []
    options = tours.resonances(moon, speed, n_max=16, m_max=6)
    crank = np.radians(row["crank_in"])
    valid = []
    for r in options:
        shape = tours.vinf_to_orbit(moon, speed, r["pump"], crank)
        if shape["rp"] > system.radius:
            valid.append(dict(r, rp=shape["rp"], ra=shape["ra"]))
    limit = tours.max_turn(moon, speed, altitude)
    return [(r, [s for s in valid if s is not r and abs(s["pump"]-r["pump"]) <= limit])
            for r in valid if abs(r["pump"]-np.radians(row["pump_in"])) <= limit]
