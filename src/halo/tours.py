"""Moon tours about a planet: classical (patched-conic) design tools.

Model. The moons move on circular, coplanar orbits about the planet; a flyby is
an instantaneous rotation of the hyperbolic excess velocity v_inf relative to
the moon, at constant magnitude. Units are km, s and rad.

Frame at an encounter: r_hat radial (away from the planet), t_hat along the
moon's velocity, n_hat = r_hat x t_hat (the moon's orbit normal). The excess
velocity is written on the "v_inf sphere" as

    v_inf = V [cos(pump) t_hat + sin(pump) (cos(crank) r_hat + sin(crank) n_hat)]

so pump is the angle between v_inf and the moon's velocity (0: fastest
planet-centred orbit, pi: slowest), crank = 0 is outbound in the moon's orbit
plane, crank = pi inbound, and crank = +-pi/2 gives the largest inclination.
The planet-centred velocity is v = v_moon t_hat + v_inf (law of cosines:
v^2 = v_moon^2 + V^2 + 2 v_moon V cos(pump)).

Contents: planet-moon systems, the v_inf sphere map and its inverse, the
Tisserand parameter, flybys between two points of the sphere, reachable
resonances, pump sequences by shortest time, the moon-to-moon Tisserand graph
and its intersections, Hohmann v_inf between two moons, cranking sequences,
non-resonant (pi) transfers, v_inf leveraging with the re-encounter phasing
solved, capture with an inbound moon flyby, orbit insertion and an endgame
chain of leveraging legs.

Moon ephemerides and three-body methods are in tours_eph and tours3b.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from math import ceil, gcd

import numpy as np

from . import constants as C

TWO_PI = 2.0 * np.pi
DAY_S = 86400.0

# Moons not in halo.constants: GM [km^3/s^2], mean radius [km], semi-major
# axis [km]. GM and radius: JPL SSD "Planetary Satellite Physical Parameters";
# semi-major axis: JPL SSD "Planetary Satellite Mean Elements" (both read
# 18 Dec 2026). The Uranian semi-major axes were not read verbatim from the
# page and should be checked before precision use.
_EXTRA_MOONS = {
    "PHOBOS": (7.087e-4, 11.08, 9375.0),
    "DEIMOS": (9.62e-5, 6.2, 23457.0),
    "MIMAS": (2.50349, 198.2, 186000.0),
    "TETHYS": (41.21353, 531.1, 295000.0),
    "DIONE": (73.11607, 561.4, 377700.0),
    "RHEA": (153.94175, 763.5, 527200.0),
    "IAPETUS": (120.51511, 734.3, 3561700.0),
    "MIRANDA": (4.3, 235.8, 129846.0),
    "ARIEL": (83.5, 578.9, 190929.0),
    "UMBRIEL": (85.1, 584.7, 265986.0),
    "TITANIA": (226.9, 788.9, 436298.0),
    "OBERON": (205.3, 761.4, 583511.0),
}

_SYSTEMS = {
    "EARTH": ("MOON",),
    "MARS": ("PHOBOS", "DEIMOS"),
    "JUPITER": ("IO", "EUROPA", "GANYMEDE", "CALLISTO"),
    "SATURN": ("MIMAS", "ENCELADUS", "TETHYS", "DIONE", "RHEA", "TITAN", "IAPETUS"),
    "URANUS": ("MIRANDA", "ARIEL", "UMBRIEL", "TITANIA", "OBERON"),
    "NEPTUNE": ("TRITON",),
}


# ------------------------------------------------------------------ systems


@dataclass(frozen=True)
class Moon:
    name: str
    gm: float          # km^3/s^2
    radius: float      # km
    sma: float         # km, circular orbit radius about the planet
    planet: str
    planet_gm: float   # km^3/s^2

    @property
    def speed(self) -> float:
        """Circular speed about the planet, km/s."""
        return float(np.sqrt(self.planet_gm / self.sma))

    @property
    def period(self) -> float:
        """Orbital period about the planet, s."""
        return float(TWO_PI * np.sqrt(self.sma**3 / self.planet_gm))

    def hill_radius(self) -> float:
        return float(self.sma * (self.gm / (3.0 * self.planet_gm)) ** (1.0 / 3.0))

    def cr3bp(self):
        """The planet-moon CR3BP with this module's constants."""
        from .models import CR3BP
        g = self.planet_gm + self.gm
        return CR3BP(mu=self.gm / g, lstar=self.sma, tstar=float(np.sqrt(self.sma**3 / g)),
                     primaries=(self.planet, self.name))


@dataclass(frozen=True)
class MoonSystem:
    planet: str
    gm: float
    radius: float
    moons: dict = field(default_factory=dict)

    @classmethod
    def system(cls, planet: str) -> "MoonSystem":
        p = planet.upper()
        if p not in _SYSTEMS:
            raise ValueError(f"no moon system for {planet!r}; available: {sorted(_SYSTEMS)}")
        gm_p = C.GM[p]
        moons = {}
        for name in _SYSTEMS[p]:
            if name in _EXTRA_MOONS:
                gm, rad, sma = _EXTRA_MOONS[name]
            else:
                gm, rad, sma = C.GM[name], C.RADIUS[name], C.SMA[name]
            moons[name] = Moon(name, gm, rad, sma, p, gm_p)
        return cls(p, gm_p, C.RADIUS[p], moons)

    def __getitem__(self, name: str) -> Moon:
        return self.moons[name.upper()]

    def names(self) -> list[str]:
        """Moon names, innermost first."""
        return sorted(self.moons, key=lambda n: self.moons[n].sma)


def systems() -> list[str]:
    return sorted(_SYSTEMS)


# ------------------------------------------------------------- v_inf sphere


def vinf_to_orbit(moon: Moon, vinf, pump, crank=0.0) -> dict:
    """Planet-centred orbit after (or before) an encounter with ``moon`` at
    excess speed ``vinf`` and the given pump and crank angles. Inputs
    broadcast. Returns a, e, inc, rp, ra, period (NaN where unbound; a < 0
    and ra = inf there) and the velocity components vt, vr, vn."""
    V, al, ka = np.broadcast_arrays(np.asarray(vinf, float), np.asarray(pump, float), np.asarray(crank, float))
    mu, am, vm = moon.planet_gm, moon.sma, moon.speed
    vt = vm + V * np.cos(al)
    vr = V * np.sin(al) * np.cos(ka)
    vn = V * np.sin(al) * np.sin(ka)
    energy = 0.5 * (vt**2 + vr**2 + vn**2) - mu / am
    h = am * np.hypot(vt, vn)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = -mu / (2.0 * energy)
        e = np.sqrt(np.maximum(0.0, 1.0 + 2.0 * energy * h**2 / mu**2))
        rp = h**2 / (mu * (1.0 + e))
        bound = energy < 0.0
        ra = np.where(bound, a * (1.0 + e), np.inf)
        period = np.where(bound, TWO_PI * np.sqrt(np.abs(a) ** 3 / mu), np.nan)
    inc = np.arctan2(np.abs(vn), vt)
    out = dict(a=a, e=e, inc=inc, rp=rp, ra=ra, period=period, vt=vt, vr=vr, vn=vn)
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def orbit_to_vinf(moon: Moon, a: float, e: float, inc: float = 0.0, outbound: bool = True) -> dict:
    """Excess speed, pump and crank at ``moon`` of the planet-centred orbit
    (a, e, inc), met where it crosses the moon's orbit radius (outbound or
    inbound). ``inc`` is measured from the moon's orbit plane; the encounter
    is at a node. Raises ValueError when the orbit does not reach the moon."""
    mu, am, vm = moon.planet_gm, moon.sma, moon.speed
    rp = a * (1.0 - e)
    ra = a * (1.0 + e) if e < 1.0 else np.inf
    tol = 1e-9 * am
    if not (rp <= am + tol and am <= ra + tol):
        raise ValueError(f"orbit rp = {rp:.1f} km, ra = {ra:.1f} km does not reach {moon.name} at {am:.1f} km")
    h = np.sqrt(mu * a * (1.0 - e * e))
    v2 = mu * (2.0 / am - 1.0 / a)
    vperp = h / am
    vt, vn = vperp * np.cos(inc), vperp * np.sin(inc)
    vr = np.sqrt(max(0.0, v2 - vperp**2)) * (1.0 if outbound else -1.0)
    V = float(np.sqrt((vt - vm) ** 2 + vr**2 + vn**2))
    if V == 0.0:
        return dict(vinf=0.0, pump=0.0, crank=0.0)
    pump = float(np.arccos(np.clip((vt - vm) / V, -1.0, 1.0)))
    crank = float(np.arctan2(vn, vr)) if (abs(vn) + abs(vr)) > 0.0 else 0.0
    return dict(vinf=V, pump=pump, crank=crank)


def tisserand(moon: Moon, a, e, inc=0.0):
    """Tisserand parameter with respect to ``moon``: a_m/a + 2 sqrt(a (1 - e^2)/a_m) cos(inc).
    For a circular moon and a patched flyby, v_inf = v_moon sqrt(3 - T)."""
    a, e, inc = np.asarray(a, float), np.asarray(e, float), np.asarray(inc, float)
    T = moon.sma / a + 2.0 * np.sqrt(a * (1.0 - e * e) / moon.sma) * np.cos(inc)
    return float(T) if np.ndim(T) == 0 else T


def pump_for_period(moon: Moon, vinf: float, period: float):
    """Pump angle giving the planet-centred period ``period`` [s] at excess
    speed ``vinf``; None when that period is outside the v_inf sphere."""
    mu, am, vm = moon.planet_gm, moon.sma, moon.speed
    a = (mu * (period / TWO_PI) ** 2) ** (1.0 / 3.0)
    v2 = mu * (2.0 / am - 1.0 / a)
    if v2 <= 0.0 or vinf <= 0.0:
        return None
    c = (v2 - vm**2 - vinf**2) / (2.0 * vm * vinf)
    if abs(c) > 1.0:
        return None
    return float(np.arccos(c))


# ------------------------------------------------------------------ flybys


def max_turn(moon: Moon, vinf: float, alt_min: float = 0.0) -> float:
    """Largest turn of v_inf in one flyby with periapsis altitude >= alt_min [km]:
    sin(delta/2) = 1 / (1 + r_p V^2 / mu_moon)."""
    rp = moon.radius + alt_min
    return float(2.0 * np.arcsin(1.0 / (1.0 + rp * vinf**2 / moon.gm)))


def turn_between(pump0, crank0, pump1, crank1) -> float:
    """Angle between two points of the v_inf sphere (spherical law of cosines)."""
    c = np.cos(pump0) * np.cos(pump1) + np.sin(pump0) * np.sin(pump1) * np.cos(crank1 - crank0)
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def flyby(moon: Moon, vinf: float, before: tuple, after: tuple, alt_min: float = 0.0) -> dict:
    """The flyby that takes v_inf from (pump, crank) = ``before`` to ``after``:
    turn angle, periapsis radius and altitude, and whether the altitude is
    at least ``alt_min``. A zero turn has an infinite periapsis radius."""
    delta = turn_between(before[0], before[1], after[0], after[1])
    s = np.sin(0.5 * delta)
    rp = np.inf if s <= 0.0 else moon.gm / vinf**2 * (1.0 / s - 1.0)
    alt = rp - moon.radius
    # 1 mm tolerance: a flyby at exactly the largest turn is feasible
    return dict(turn=delta, rp=float(rp), altitude=float(alt), feasible=bool(alt >= alt_min - 1e-6),
                max_turn=max_turn(moon, vinf, alt_min))


# -------------------------------------------------------------- resonances


def resonances(moon: Moon, vinf: float, n_max: int = 8, m_max: int = 8, planet_radius: float = 0.0) -> list[dict]:
    """Resonant returns reachable at excess speed ``vinf``: n moon revolutions
    to m spacecraft revolutions (n and m coprime), spacecraft period
    (n/m) x moon period. Each entry has n, m, pump, a, e, rp, ra, period and
    the time to the next encounter (n moon periods). Orbits with periapsis
    below ``planet_radius`` are left out. Sorted by decreasing period."""
    out = []
    Tm = moon.period
    for n in range(1, n_max + 1):
        for m in range(1, m_max + 1):
            if gcd(n, m) != 1:
                continue
            T = n / m * Tm
            pump = pump_for_period(moon, vinf, T)
            if pump is None:
                continue
            o = vinf_to_orbit(moon, vinf, pump)
            if o["rp"] < planet_radius:
                continue
            out.append(dict(n=n, m=m, pump=pump, a=o["a"], e=o["e"], rp=o["rp"], ra=o["ra"],
                            period=T, time=n * Tm))
    out.sort(key=lambda d: -d["period"])
    return out


def pump_sequence(moon: Moon, vinf: float, period_start: float, period_target: float, *,
                  alt_min: float = 100.0, n_max: int = 8, m_max: int = 8, planet_radius: float = 0.0,
                  time_per_flyby: float = 0.0) -> dict:
    """Shortest-time chain of same-moon resonant transfers from an orbit of
    period ``period_start`` [s] to the first resonance at or beyond
    ``period_target`` (below it when pumping down, above it when pumping up).
    A resonance within 0.2 % of the target counts as reaching it, so that a
    rounded target (7.10 days for the 2:1 orbit of 7.104) gives that orbit.

    In-plane model: the crank angle is kept, so each flyby changes the pump
    angle by at most ``max_turn(moon, vinf, alt_min)``, and after an n:m
    transfer the spacecraft meets the moon again at the same point with the
    same v_inf. Dijkstra over the reachable resonances; the cost of a leg is
    its n moon periods plus ``time_per_flyby``.

    Returns dict(found, legs, total_time, flybys, max_turn). Each leg has the
    resonance, its orbit, the flyby that leads onto it (turn, altitude) and
    the cumulative time."""
    pump0 = pump_for_period(moon, vinf, period_start)
    if pump0 is None:
        raise ValueError("the starting period is not on the v_inf sphere at this excess speed")
    dmax = max_turn(moon, vinf, alt_min)
    res = resonances(moon, vinf, n_max, m_max, planet_radius)
    down = period_target < period_start
    # only resonances between start and target (and the first ones beyond it) are useful
    if down:
        res = [r for r in res if r["period"] < period_start]
        is_goal = [r["period"] <= 1.002 * period_target for r in res]
    else:
        res = [r for r in res if r["period"] > period_start]
        is_goal = [r["period"] >= 0.998 * period_target for r in res]
    pumps = [pump0] + [r["pump"] for r in res]          # node 0 is the start
    N = len(pumps)
    dist = [np.inf] * N
    prev = [-1] * N
    dist[0] = 0.0
    heap = [(0.0, 0)]
    goal = -1
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        if i > 0 and is_goal[i - 1]:
            goal = i
            break
        for j in range(1, N):
            if j == i or abs(pumps[j] - pumps[i]) > dmax:
                continue
            nd = d + res[j - 1]["time"] + time_per_flyby + 1e-3     # 1 ms: of two chains that take equally long, the one with fewer flybys
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                heapq.heappush(heap, (nd, j))
    if goal < 0:
        return dict(found=False, legs=[], total_time=np.nan, flybys=0, max_turn=dmax)
    chain = []
    k = goal
    while k > 0:
        chain.append(k)
        k = prev[k]
    chain.reverse()
    legs, last, t = [], 0, 0.0
    for k in chain:
        r = dict(res[k - 1])
        fb = flyby(moon, vinf, (pumps[last], 0.0), (pumps[k], 0.0), alt_min)
        t += r["time"]
        r.update(turn=fb["turn"], flyby_altitude=fb["altitude"], t_cumulative=t)
        legs.append(r)
        last = k
    return dict(found=True, legs=legs, total_time=t, flybys=len(legs), max_turn=dmax)


def first_tour(moon: Moon, *, alt_min: float = 100.0, planet_radius: float = 0.0) -> dict:
    """A resonance-hopping problem that has a solution, to start from: the highest v_inf (in steps, as a fraction of the
    moon's speed) at which three to ten flybys lead from a long orbit to a short one. The first orbit has a period of
    200 days, or 95 % of the longest one that this v_inf reaches when it cannot leave the planet."""
    best = None
    for f in (1.1, 0.8, 0.6, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03):
        V = round(f * moon.speed, 2 if moon.speed * f < 1 else 1)
        longest = float(vinf_to_orbit(moon, V, 1e-6)["period"])
        start = 200.0 * DAY_S if not np.isfinite(longest) or longest > 210.0 * DAY_S else 0.95 * longest
        for k in (2.0, 3.0, 4.0, 1.5, 4 / 3, 1.25, 1.2, 1.15, 1.1, 1.05):
            target = k * moon.period
            if target > (0.75 if k > 1.5 else 0.97) * start:
                continue
            q = pump_sequence(moon, V, start, target, alt_min=alt_min, planet_radius=planet_radius)
            if q["found"] and 3 <= q["flybys"] <= 10:
                return dict(vinf=V, period_start=start, period_target=target, flybys=q["flybys"])
            if q["found"] and q["flybys"] and best is None:
                best = dict(vinf=V, period_start=start, period_target=target, flybys=q["flybys"])
    return best or dict(vinf=round(0.3 * moon.speed, 1), period_start=200.0 * DAY_S, period_target=4.0 * moon.period, flybys=0)


# ------------------------------------------------------- Tisserand graph


def tisserand_graph(system: MoonSystem, vinf_levels, moons=None, n: int = 181) -> dict:
    """Constant-v_inf contours in (rp, ra) [km] for the moons of ``system``
    (in-plane, pump angle from 0 to pi). Returns
    {moon: [dict(vinf, pump, rp, ra, period)]}; unbound points are NaN."""
    pump = np.linspace(0.0, np.pi, n)
    out = {}
    for name in (moons or system.names()):
        moon = system[name]
        curves = []
        for V in vinf_levels:
            o = vinf_to_orbit(moon, V, pump)
            bound = np.isfinite(o["ra"])
            curves.append(dict(vinf=float(V), pump=pump, rp=np.where(bound, o["rp"], np.nan),
                               ra=np.where(bound, o["ra"], np.nan), period=o["period"]))
        out[moon.name] = curves
    return out


def tisserand_intersections(system: MoonSystem, graph: dict, moon1: str, moon2: str) -> list[dict]:
    """Crossings of the contours of two moons in (rp, ra): planet-centred
    orbits that meet moon1 at vinf1 and moon2 at vinf2. Each entry has vinf1,
    vinf2, rp, ra, period and the pump angle at each moon."""
    from .cr3bp import _polyline_intersections
    m1, m2 = system[moon1], system[moon2]
    out = []
    for c1 in graph[m1.name]:
        P = np.column_stack([c1["rp"], c1["ra"]])
        P = P[np.all(np.isfinite(P), axis=1)]
        if len(P) < 2:
            continue
        for c2 in graph[m2.name]:
            Q = np.column_stack([c2["rp"], c2["ra"]])
            Q = Q[np.all(np.isfinite(Q), axis=1)]
            if len(Q) < 2:
                continue
            for i, s, _j, _u in _polyline_intersections(P, Q):
                rp, ra = P[i] + s * (P[i + 1] - P[i])
                a, e = 0.5 * (rp + ra), (ra - rp) / (ra + rp)
                out.append(dict(vinf1=c1["vinf"], vinf2=c2["vinf"], rp=float(rp), ra=float(ra),
                                period=float(TWO_PI * np.sqrt(a**3 / system.gm)),
                                pump1=orbit_to_vinf(m1, a, e)["pump"], pump2=orbit_to_vinf(m2, a, e)["pump"]))
    return out


def hohmann_vinf(system: MoonSystem, moon1: str, moon2: str) -> dict:
    """Excess speeds at two moons on the Hohmann transfer between their
    orbits (the lowest v_inf pair that links them), and its flight time."""
    m1, m2 = system[moon1], system[moon2]
    a = 0.5 * (m1.sma + m2.sma)
    v1 = np.sqrt(system.gm * (2.0 / m1.sma - 1.0 / a))
    v2 = np.sqrt(system.gm * (2.0 / m2.sma - 1.0 / a))
    return dict(vinf1=float(abs(v1 - m1.speed)), vinf2=float(abs(v2 - m2.speed)),
                tof=float(np.pi * np.sqrt(a**3 / system.gm)), a=float(a),
                e=float(abs(m2.sma - m1.sma) / (m1.sma + m2.sma)))


# ----------------------------------------------------------------- cranking


def max_crank_step(moon: Moon, vinf: float, pump: float, alt_min: float = 0.0) -> float:
    """Largest change of crank angle in one flyby at constant pump angle.
    From the spherical law of cosines with both points at the same pump:
    cos(delta) = cos^2(pump) + sin^2(pump) cos(dcrank)."""
    s2 = np.sin(pump) ** 2
    if s2 <= 0.0:
        return float(np.pi)
    c = (np.cos(max_turn(moon, vinf, alt_min)) - np.cos(pump) ** 2) / s2
    return float(np.pi) if c <= -1.0 else float(np.arccos(min(1.0, c)))


def crank_sequence(moon: Moon, vinf: float, n: int, m: int, crank_start: float, crank_end: float, *,
                   alt_min: float = 100.0) -> dict:
    """Flybys that rotate the crank angle from ``crank_start`` to
    ``crank_end`` while staying on the n:m resonance (constant pump angle and
    period), in equal steps no larger than ``max_crank_step``. Each flyby is
    followed by n moon periods. The inclination to the moon's orbit plane is
    largest at crank = +-pi/2.

    Returns dict(found, legs, total_time, flybys, pump, crank_step_max,
    inc_max); each leg has crank, inc, turn, flyby_altitude, t_cumulative."""
    pump = pump_for_period(moon, vinf, n / m * moon.period)
    if pump is None:
        raise ValueError(f"the {n}:{m} resonance is not on the v_inf sphere at this excess speed")
    step = max_crank_step(moon, vinf, pump, alt_min)
    inc_max = vinf_to_orbit(moon, vinf, pump, 0.5 * np.pi)["inc"]
    d = crank_end - crank_start
    if d == 0.0:
        return dict(found=True, legs=[], total_time=0.0, flybys=0, pump=pump, crank_step_max=step, inc_max=inc_max)
    k = int(ceil(abs(d) / step - 1e-12))
    legs, last, t = [], crank_start, 0.0
    for i in range(1, k + 1):
        cr = crank_start + d * i / k
        fb = flyby(moon, vinf, (pump, last), (pump, cr), alt_min)
        t += n * moon.period
        legs.append(dict(n=n, m=m, crank=cr, inc=vinf_to_orbit(moon, vinf, pump, cr)["inc"],
                         turn=fb["turn"], flyby_altitude=fb["altitude"], t_cumulative=t))
        last = cr
    return dict(found=True, legs=legs, total_time=t, flybys=k, pump=pump, crank_step_max=step, inc_max=inc_max)


# ------------------------------------------------- non-resonant transfers


def _mean_anomaly(theta, e):
    """Mean anomaly in (-pi, pi] of true anomaly ``theta`` on an ellipse."""
    E = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(0.5 * theta), np.sqrt(1.0 + e) * np.cos(0.5 * theta))
    return E - e * np.sin(E)


def _time_between(theta_a, theta_b, e, period):
    """Time from true anomaly theta_a forward to theta_b (less than one period)."""
    return ((_mean_anomaly(theta_b, e) - _mean_anomaly(theta_a, e)) % TWO_PI) / TWO_PI * period


def pi_transfers(moon: Moon, vinf: float, k_max: int = 3, j_max: int = 3) -> list[dict]:
    """Non-resonant (pi) transfers at excess speed ``vinf``: inclined orbits
    that leave the moon at one node and meet it again at the opposite node,
    after the moon has made k + 1/2 revolutions and the spacecraft j full
    revolutions plus the arc between the nodes.

    Both nodes lie at the moon's orbit radius, so the semi-latus rectum is
    a_moon and the nodes are at true anomaly +-pi/2. Then, with v_m the moon's
    speed: transverse speed = v_m, radial speed = +-e v_m, and
    v_inf^2 = v_m^2 [e^2 + 2 (1 - cos i)], which gives the inclination i for
    each eccentricity e. The eccentricity follows from the timing condition
    (Kepler's equation between the nodes). The arc passes through apoapsis
    (outbound departure) or periapsis (inbound departure). The crank angle
    changes by pi across the transfer.

    Returns a list of dict(j, k, via, e, a, inc, period, tof, pump,
    crank_depart, crank_arrive, rp, ra), sorted by time of flight. The mirror
    solutions (negative crank) are not listed."""
    from scipy.optimize import brentq
    vm, am, Tm = moon.speed, moon.sma, moon.period
    e_hi = min(vinf / vm, 1.0 - 1e-9)

    def tof(e, j, via):
        T = Tm * (1.0 - e * e) ** -1.5
        M1 = np.arccos(e) - e * np.sqrt(1.0 - e * e)
        return T * (j + (1.0 - M1 / np.pi if via == "apoapsis" else M1 / np.pi))

    def solution(e, j, k, via):
        ci = 1.0 - 0.5 * ((vinf / vm) ** 2 - e * e)
        if abs(ci) > 1.0:
            return None
        inc = float(np.arccos(ci))
        vr = e * vm if via == "apoapsis" else -e * vm
        vn = vm * np.sin(inc)
        pump = float(np.arccos(np.clip(vm * (ci - 1.0) / vinf, -1.0, 1.0)))
        crank = float(np.arctan2(vn, vr))
        a = am / (1.0 - e * e)
        return dict(j=j, k=k, via=via, e=float(e), a=float(a), inc=inc, period=float(Tm * (1.0 - e * e) ** -1.5),
                    tof=float((k + 0.5) * Tm), pump=pump, crank_depart=crank,
                    crank_arrive=float(np.arctan2(-vn, -vr)), rp=float(a * (1.0 - e)), ra=float(a * (1.0 + e)))

    out = []
    grid = np.linspace(1e-6, e_hi, 400)
    for j in range(j_max + 1):
        for k in range(k_max + 1):
            if j == k:                                   # circular inclined orbit
                s = solution(0.0, j, k, "apoapsis")
                if s is not None:
                    s["via"] = "circular"
                    out.append(s)
            for via in ("apoapsis", "periapsis"):
                f = np.array([tof(e, j, via) for e in grid]) - (k + 0.5) * Tm
                for i in np.nonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
                    e = brentq(lambda x: tof(x, j, via) - (k + 0.5) * Tm, grid[i], grid[i + 1], xtol=1e-14)
                    s = solution(e, j, k, via)
                    if s is not None:
                        out.append(s)
    out.sort(key=lambda d: (d["tof"], d["e"]))
    return out


# ------------------------------------------------------- v_inf leveraging


def leveraging(moon: Moon, vinf: float, n: int, m: int, dv: float, *, exterior: bool = True,
               burn_rev: int = 0, depart_outbound: bool | None = None,
               arrive_outbound: bool | None = None) -> dict:
    """v_inf leveraging near the n:m resonance (in-plane): leave the moon at
    excess speed ``vinf``, apply the tangential manoeuvre ``dv`` [km/s,
    positive along the velocity] at apoapsis (``exterior``) or periapsis
    (interior), and meet the moon again. The departure pump angle is solved
    so that the moon is at the re-encounter point (phasing).

    Phasing condition. Let theta_1 and theta_2 be the true anomalies of the
    departure and arrival crossings of the moon's orbit, theta_b the apsis of
    the burn (pi or 0), K1 = ``burn_rev`` full revolutions before the burn and
    K2 = m - 1 - K1 after it. The spacecraft sweeps
    dtheta = (theta_b - theta_1) mod 2pi + (theta_2 - theta_b) mod 2pi + 2pi (m - 1)
    in the time t (Kepler's equation on each orbit); the moon sweeps
    n_moon t. They meet when n_moon t = dtheta + 2pi (n - m). With dv = 0 and
    the same crossing type at both ends this is the n:m resonance.

    Defaults: both crossings outbound for exterior leveraging, inbound for
    interior. Returns dict(vinf_out, pump, pump_out, crank, crank_out, dv,
    t_burn, tof, orbit1, orbit2, gain) with gain = (vinf_out - vinf)/|dv|.
    Raises ValueError when no phased solution exists near the resonance."""
    from scipy.optimize import brentq
    mu, am, nm = moon.planet_gm, moon.sma, TWO_PI / moon.period
    if not 0 <= burn_rev <= m - 1:
        raise ValueError("burn_rev must be between 0 and m - 1")
    dep_out = exterior if depart_outbound is None else depart_outbound
    arr_out = exterior if arrive_outbound is None else arrive_outbound
    pump_res = pump_for_period(moon, vinf, n / m * moon.period)
    if pump_res is None:
        raise ValueError(f"the {n}:{m} resonance is not on the v_inf sphere at this excess speed")
    theta_b = np.pi if exterior else 0.0
    K1, K2 = burn_rev, m - 1 - burn_rev

    def crossing(a, e, outbound):
        c = (a * (1.0 - e * e) / am - 1.0) / e
        if abs(c) > 1.0:
            return None
        th = np.arccos(c)
        return th if outbound else -th

    def legs(pump):
        o1 = vinf_to_orbit(moon, vinf, pump, 0.0 if dep_out else np.pi)
        a1, e1 = o1["a"], o1["e"]
        if not (a1 > 0.0 and 0.0 < e1 < 1.0):
            return None
        th1 = crossing(a1, e1, dep_out)
        if th1 is None:
            return None
        rb = a1 * (1.0 + e1) if exterior else a1 * (1.0 - e1)
        vb = np.sqrt(mu * (2.0 / rb - 1.0 / a1)) + dv
        if vb <= 0.0:
            return None
        en = 0.5 * vb * vb - mu / rb
        if en >= 0.0:
            return None
        a2 = -mu / (2.0 * en)
        e2 = 1.0 - rb * vb * vb / mu          # > 0: burn point is apoapsis; < 0: periapsis
        if exterior != (e2 > 0.0) or e2 == 0.0:
            return None
        e2 = abs(e2)
        th2 = crossing(a2, e2, arr_out)
        if th2 is None:
            return None
        T1, T2 = TWO_PI * np.sqrt(a1**3 / mu), TWO_PI * np.sqrt(a2**3 / mu)
        t1 = _time_between(th1, theta_b, e1, T1) + K1 * T1
        t2 = _time_between(theta_b, th2, e2, T2) + K2 * T2
        dth = (theta_b - th1) % TWO_PI + (th2 - theta_b) % TWO_PI + TWO_PI * (m - 1)
        return dict(g=nm * (t1 + t2) - dth - TWO_PI * (n - m), t_burn=t1, tof=t1 + t2,
                    a1=a1, e1=e1, a2=a2, e2=e2)

    def g(pump):
        r = legs(pump)
        return np.nan if r is None else r["g"]

    grid = np.linspace(max(1e-4, pump_res - 0.6), min(np.pi - 1e-4, pump_res + 0.6), 601)
    vals = np.array([g(x) for x in grid])
    roots = []
    for i in range(len(grid) - 1):
        f0, f1 = vals[i], vals[i + 1]
        if np.isfinite(f0) and np.isfinite(f1) and f0 * f1 <= 0.0 and abs(f0 - f1) < 1.0:
            roots.append(grid[i] if f0 == 0.0 else brentq(g, grid[i], grid[i + 1], xtol=1e-14))
    if not roots:
        raise ValueError("no phased leveraging solution near the resonance for this manoeuvre")
    pump = float(min(roots, key=lambda x: abs(x - pump_res)))
    r = legs(pump)
    arr = orbit_to_vinf(moon, r["a2"], r["e2"], outbound=arr_out)
    orbit = lambda a, e: dict(a=float(a), e=float(e), rp=float(a * (1 - e)), ra=float(a * (1 + e)),
                              period=float(TWO_PI * np.sqrt(a**3 / mu)))
    return dict(vinf_out=arr["vinf"], pump=pump, pump_out=arr["pump"],
                crank=0.0 if dep_out else float(np.pi), crank_out=0.0 if arr_out else float(np.pi),
                dv=float(dv), t_burn=float(r["t_burn"]), tof=float(r["tof"]),
                orbit1=orbit(r["a1"], r["e1"]), orbit2=orbit(r["a2"], r["e2"]),
                gain=float((arr["vinf"] - vinf) / abs(dv)) if dv != 0.0 else np.nan)


def leveraging_to_vinf(moon: Moon, vinf: float, vinf_target: float, n: int, m: int, *,
                       dv_max: float = 0.5, **kw) -> dict:
    """The smallest manoeuvre (|dv| <= dv_max) for which ``leveraging`` near
    the n:m resonance changes the excess speed from ``vinf`` to
    ``vinf_target``. Keyword arguments go to ``leveraging``."""
    from scipy.optimize import brentq

    def f(dv):
        try:
            return leveraging(moon, vinf, n, m, dv, **kw)["vinf_out"] - vinf_target
        except ValueError:
            return np.nan

    best = None
    for sgn in (1.0, -1.0):
        xs = sgn * np.linspace(0.0, dv_max, 41)
        fs = [f(x) for x in xs]
        for i in range(len(xs) - 1):
            if np.isfinite(fs[i]) and np.isfinite(fs[i + 1]) and fs[i] * fs[i + 1] <= 0.0:
                dv = xs[i] if fs[i] == 0.0 else brentq(f, xs[i], xs[i + 1], xtol=1e-13)
                if best is None or abs(dv) < abs(best):
                    best = dv
                break
    if best is None:
        raise ValueError(f"v_inf = {vinf_target} km/s is not reached with |dv| <= {dv_max} km/s on the {n}:{m} resonance")
    return leveraging(moon, vinf, n, m, float(best), **kw)


# ---------------------------------------------------- capture and endgame


def insertion_dv(moon: Moon, vinf: float, altitude: float, e: float = 0.0) -> float:
    """Manoeuvre at the periapsis of the flyby hyperbola that leaves the
    spacecraft in an orbit about the moon with that periapsis and
    eccentricity ``e``: sqrt(V^2 + 2 mu/r) - sqrt(mu (1 + e)/r)."""
    r = moon.radius + altitude
    return float(np.sqrt(vinf**2 + 2.0 * moon.gm / r) - np.sqrt(moon.gm * (1.0 + e) / r))


def capture(moon: Moon, vinf_planet: float, rp_arrival: float, period_target: float, *,
            alt_min: float = 100.0, rp_min: float = 0.0, n: int = 721) -> dict:
    """Planet orbit insertion with a moon flyby on the way in (in-plane).

    The arrival hyperbola (excess speed ``vinf_planet`` at the planet,
    periapsis radius ``rp_arrival``) crosses the moon's orbit inbound. A
    flyby there turns v_inf by up to the limit set by ``alt_min``, which
    changes the planet-centred energy and periapsis; the insertion burn at
    the new periapsis then gives the period ``period_target``. The turn is
    chosen to minimise that burn, with the periapsis kept above ``rp_min``.

    Returns dict(dv, dv_no_flyby, saving, vinf_moon, pump_before, pump_after,
    turn, flyby_altitude, rp, energy_change). ``dv_no_flyby`` is the burn at
    ``rp_arrival`` without the moon."""
    mu = moon.planet_gm
    a_h = -mu / vinf_planet**2
    e_h = 1.0 - rp_arrival / a_h
    s = orbit_to_vinf(moon, a_h, e_h, outbound=False)
    a_t = (mu * (period_target / TWO_PI) ** 2) ** (1.0 / 3.0)

    def burn(energy, rp):
        return np.sqrt(2.0 * (energy + mu / rp)) - np.sqrt(np.maximum(0.0, mu * (2.0 / rp - 1.0 / a_t)))

    dv0 = float(burn(0.5 * vinf_planet**2, rp_arrival))
    dmax = max_turn(moon, s["vinf"], alt_min)
    pumps = np.linspace(max(0.0, s["pump"] - dmax), min(np.pi, s["pump"] + dmax), n)
    o = vinf_to_orbit(moon, s["vinf"], pumps, np.pi)
    energy = 0.5 * (o["vt"] ** 2 + o["vr"] ** 2) - mu / moon.sma
    ok = (o["rp"] >= rp_min) & (o["rp"] < 2.0 * a_t)
    dv = np.where(ok, burn(energy, o["rp"]), np.inf)
    i = int(np.argmin(dv))
    fb = flyby(moon, s["vinf"], (s["pump"], np.pi), (float(pumps[i]), np.pi), alt_min)
    return dict(dv=float(dv[i]), dv_no_flyby=dv0, saving=float(dv0 - dv[i]), vinf_moon=s["vinf"],
                pump_before=s["pump"], pump_after=float(pumps[i]), turn=fb["turn"],
                flyby_altitude=fb["altitude"], rp=float(o["rp"][i]),
                energy_change=float(energy[i] - 0.5 * vinf_planet**2))


def endgame(moon: Moon, vinf_start: float, steps, *, altitude: float = 200.0, e_orbit: float = 0.0,
            alt_min: float = 50.0, **kw) -> dict:
    """A chain of leveraging legs at one moon that lowers the excess speed
    before orbit insertion. ``steps`` is a list of (n, m, vinf_after): each
    leg is ``leveraging_to_vinf`` on that resonance (or (n, m, vinf_after,
    dv) to give the burn directly). Between legs a flyby
    turns v_inf from the arrival pump angle of one leg to the departure pump
    angle of the next; its altitude is reported and checked against
    ``alt_min``. The chain is given, not optimised.

    Returns dict(legs, dv_leveraging, dv_insertion, dv_total, dv_direct,
    total_time, feasible), where dv_direct is the insertion from
    ``vinf_start`` without leveraging."""
    V, legs, t, dv_sum, feasible, prev = vinf_start, [], 0.0, 0.0, True, None
    for step in steps:
        n_, m_, v_after = step[:3]
        # a fourth entry is the burn itself (as endgame_steps returns it): no solve needed
        leg = (leveraging(moon, V, n_, m_, step[3], **kw) if len(step) > 3
               else leveraging_to_vinf(moon, V, v_after, n_, m_, **kw))
        if prev is not None:
            fb = flyby(moon, V, (prev["pump_out"], prev["crank_out"]), (leg["pump"], leg["crank"]), alt_min)
            leg.update(turn=fb["turn"], flyby_altitude=fb["altitude"])
            feasible = feasible and fb["feasible"]
        t += leg["tof"]
        dv_sum += abs(leg["dv"])
        leg.update(n=n_, m=m_, vinf_in=V, t_cumulative=t)
        legs.append(leg)
        V, prev = leg["vinf_out"], leg
    dv_ins = insertion_dv(moon, V, altitude, e_orbit)
    return dict(legs=legs, dv_leveraging=dv_sum, dv_insertion=dv_ins, dv_total=dv_sum + dv_ins,
                dv_direct=insertion_dv(moon, vinf_start, altitude, e_orbit), total_time=t, feasible=feasible)


# ------------------------------------------------- flybys from an SPK kernel


def flybys_from_spk(kernels, spacecraft: int, planet: str, t0: str, t1: str, *, moons=None,
                    alt_max: float = 50000.0, step: float = 600.0, offset: float = 86400.0,
                    frame: str = "ECLIPJ2000", details=False) -> list[dict]:
    """Moon flybys of a spacecraft trajectory stored in SPICE kernels, with
    the patched-conic quantities of each one.

    ``kernels``: files to load (leapseconds, spacecraft SPK, satellite SPK);
    ``spacecraft``: NAIF id; ``t0``, ``t1``: UTC strings. The distance to
    each moon is sampled every ``step`` seconds and each minimum below
    ``alt_max`` [km altitude] is refined.

    For each flyby: moon, utc, et, altitude, the excess speed from the state
    at closest approach (v_inf^2 = v^2 - 2 mu/r, relative to the moon), the
    turn angle of that hyperbola, pump and crank before and after (asymptote
    directions in the moon's frame), the planet-centred period the patched
    model predicts after the flyby (period_patched: moon velocity plus
    outgoing v_inf at the moon's position), and the osculating
    planet-centred period read from the kernel ``offset`` seconds after
    closest approach (period_spk). Moon GM and radius are this module's.
    """
    import spiceypy as sp
    from scipy.optimize import minimize_scalar
    system = MoonSystem.system(planet)
    names = [m.upper() for m in (moons or system.names())]
    kernels = [str(k) for k in kernels]
    for k in kernels:
        sp.furnsh(k)
    try:
        pid = sp.bodn2c(system.planet)
        et0, et1 = sp.str2et(t0), sp.str2et(t1)
        ets = np.arange(et0, et1, step)
        sc = str(spacecraft)

        def rel(et, target, centre):
            return np.asarray(sp.spkezr(target, et, frame, "NONE", centre)[0])

        out = []
        for name in names:
            moon = system[name]
            mid = str(sp.bodn2c(name))
            d = np.linalg.norm(np.asarray(sp.spkpos(sc, ets, frame, "NONE", mid)[0]), axis=1)
            idx = np.nonzero((d[1:-1] < d[:-2]) & (d[1:-1] <= d[2:]) & (d[1:-1] < moon.radius + 20.0 * alt_max))[0] + 1
            for i in idx:
                # Work in local seconds so the bounded solver's relative
                # tolerance is not multiplied by a billion-second epoch.
                epoch = ets[i]
                res = minimize_scalar(lambda dt: np.linalg.norm(rel(epoch + dt, sc, mid)[:3]),
                                      bounds=(-step, step), method="bounded", options=dict(xatol=1e-5))
                et = float(epoch + res.x)
                s = rel(et, sc, mid)
                r, v = s[:3], s[3:]
                rn, vn = np.linalg.norm(r), np.linalg.norm(v)
                if rn - moon.radius > alt_max:
                    continue
                V2 = vn**2 - 2.0 * moon.gm / rn
                if V2 <= 0.0:
                    continue
                V = np.sqrt(V2)
                ecc = 1.0 + rn * V2 / moon.gm
                rh = r / rn
                tangent = v - rh * np.dot(v, rh)
                vh = tangent / np.linalg.norm(tangent)
                c = np.sqrt(1.0 - 1.0 / ecc**2)
                s_in, s_out = c * vh + rh / ecc, c * vh - rh / ecc     # asymptote directions
                ms = rel(et, mid, str(pid))
                rm, vm = ms[:3], ms[3:]
                e_r = rm / np.linalg.norm(rm)
                e_n = np.cross(rm, vm)
                e_n /= np.linalg.norm(e_n)
                e_t = np.cross(e_n, e_r)

                def angles(sdir):
                    pump = np.arccos(np.clip(sdir @ e_t, -1.0, 1.0))
                    return float(pump), float(np.arctan2(sdir @ e_n, sdir @ e_r))

                def period(rr, vv):
                    en = 0.5 * (vv @ vv) - system.gm / np.linalg.norm(rr)
                    return float(TWO_PI * np.sqrt((-system.gm / (2.0 * en)) ** 3 / system.gm)) if en < 0.0 else np.nan

                p_in, k_in = angles(s_in)
                p_out, k_out = angles(s_out)
                after = rel(et + offset, sc, str(pid))
                before = rel(et - offset, sc, str(pid))
                out.append(dict(moon=name, et=et, utc=sp.et2utc(et, "ISOC", 0), altitude=float(rn - moon.radius),
                                vinf=float(V), turn=float(2.0 * np.arcsin(1.0 / ecc)),
                                pump_in=p_in, crank_in=k_in, pump_out=p_out, crank_out=k_out,
                                period_patched=period(rm, vm + V * s_out),
                                period_spk=period(after[:3], after[3:]),
                                period_before_spk=period(before[:3], before[3:]),
                                moon_period=float(TWO_PI / (np.linalg.norm(vm) / np.linalg.norm(rm)))))
                if details:
                    from .mga import bplane
                    from .encounters import elements
                    b = bplane(V*s_in, V*s_out, moon.gm, e_n)
                    _, rp, ra = elements(system.gm, after[:3], after[3:])
                    out[-1].update(BT=b["BT"], BR=b["BR"], asym_in=V*s_in, asym_out=V*s_out, rp=rp, ra=ra)
        out.sort(key=lambda f: f["et"])
        return out
    finally:
        for k in kernels:
            sp.unload(k)


def nearest_resonance(period: float, moon_period: float, n_max: int = 8, m_max: int = 8, tol: float = 0.02):
    """The low-order n:m (moon revolutions : spacecraft revolutions) whose
    period ratio n/m is within ``tol`` (relative) of period/moon_period, with
    the smallest n + m; None when there is none."""
    ratio, best = period / moon_period, None
    for n in range(1, n_max + 1):
        for m in range(1, m_max + 1):
            if gcd(n, m) == 1 and abs(n / m / ratio - 1.0) <= tol and (best is None or n + m < sum(best)):
                best = (n, m)
    return best


# ------------------------------------------------ Tisserand-Poincare graph


def tisserand_poincare_graph(system: MoonSystem, levels=None, moons=None, n: int = 400,
                             a_range: tuple = (0.3, 6.0)) -> dict:
    """Constant-Tisserand contours in (rp, ra) [km] for the moons of
    ``system`` (in-plane), including levels above 3 where no patched-conic
    flyby exists (v_inf^2 = v_moon^2 (3 - T) < 0) and the spacecraft can only
    reach the moon through the L1/L2 necks.

    Far from the moon the Jacobi constant of the planet-moon CR3BP equals the
    Tisserand parameter to first order in the mass ratio, so a ballistic
    trajectory, flybys of that moon included, stays on one contour; only a
    manoeuvre or another moon moves it across contours (Campagnola and
    Russell, "Endgame problem part 2", J. Guid. Control Dyn. 33(2), 2010).

    For each level T the contour is parametrised by the semi-major axis a
    (in units of the moon's): e^2 = 1 - (T - 1/a)^2 / (4 a), from
    T = 1/a + 2 sqrt(a (1 - e^2)). ``a_range`` is in moon semi-major axes.

    ``levels``: Tisserand values; default per moon is 3 - (v/v_moon)^2 for a
    few excess speeds together with the Jacobi constants of L1 and L2.
    Returns {moon: dict(C_L1, C_L2, curves=[dict(T, vinf, a, rp, ra)])};
    points with no real orbit are NaN, and vinf is NaN for T > 3. A contour
    above 3 has two branches, inside and outside the moon's orbit; they end
    on circular orbits, with NaN between them."""
    base = np.unique(np.r_[np.linspace(a_range[0], a_range[1], n), 1.0, 1.0 - np.geomspace(1e-6, 0.2, 60), 1.0 + np.geomspace(1e-6, 0.2, 60)])
    out = {}
    for name in (moons or system.names()):
        moon = system[name]
        model = moon.cr3bp()
        L = model.lagrange_points()
        cl = {k: float(model.jacobi(np.r_[np.atleast_1d(L[k])[:3], 0.0, 0.0, 0.0][:6])) for k in ("L1", "L2")}
        lv = levels
        if lv is None:
            lv = sorted({cl["L1"], cl["L2"], 3.0} | {3.0 - x**2 for x in (0.05, 0.1, 0.2, 0.3, 0.4)})
        curves = []
        for T in lv:
            a = base
            if T > 3.0:                                  # e = 0 where 2 x^3 - T x^2 + 1 = 0, x = sqrt(a)
                x = np.roots([2.0, -T, 0.0, 1.0])
                lo, hi = np.sort(x[(abs(x.imag) < 1e-9) & (x.real > 0)].real)**2
                u = np.geomspace(1e-9, 0.2, 60)
                a = np.sort(np.r_[base[(base < lo) | (base > hi)], lo * (1.0 - u), 0.5 * (lo + hi), hi * (1.0 + u)])
            with np.errstate(invalid="ignore"):
                e2 = 1.0 - (T - 1.0 / a) ** 2 / (4.0 * a)
                ok = (e2 >= 0.0) & (T - 1.0 / a > 0.0)
                e = np.sqrt(np.where(ok, e2, np.nan))
            curves.append(dict(T=float(T), vinf=float(moon.speed * np.sqrt(3.0 - T)) if T <= 3.0 else np.nan,
                               a=a * moon.sma, rp=a * (1.0 - e) * moon.sma, ra=a * (1.0 + e) * moon.sma))
        out[moon.name] = dict(C_L1=cl["L1"], C_L2=cl["L2"], curves=curves)
    return out


def classify_legs(flybys: list[dict], tol: float = 0.01) -> list[dict]:
    """Label the leg after each flyby of ``flybys_from_spk`` by what comes
    next: "n:m" when the next flyby is at the same moon after n moon periods
    (within ``tol`` of an integer; m from the kernel period), "pi k" when it
    is after k + 1/2 moon periods (non-resonant, opposite node), "non-resonant"
    for any other same-moon return, "to <MOON>" otherwise, and "end" for the
    last. Returns copies of the entries with ``leg`` and ``leg_time``."""
    out = []
    for i, f in enumerate(flybys):
        g = dict(f)
        if i + 1 == len(flybys):
            g.update(leg="end", leg_time=np.nan)
        else:
            nxt = flybys[i + 1]
            dt = nxt["et"] - f["et"]
            g["leg_time"] = float(dt)
            x = dt / f["moon_period"]
            if nxt["moon"] != f["moon"]:
                g["leg"] = "to " + nxt["moon"]
            elif abs(x - round(x)) < tol * max(1.0, x):
                m = int(round(dt / f["period_spk"])) if np.isfinite(f["period_spk"]) else 0
                g["leg"] = f"{int(round(x))}:{m}"
            elif abs(x - np.floor(x) - 0.5) < tol * max(1.0, x):
                g["leg"] = f"pi {int(np.floor(x))}"
            else:
                g["leg"] = "non-resonant"
        out.append(g)
    return out


def endgame_steps(moon: Moon, vinf_start: float, vinf_end: float | None = None, *, dv_step: float = 0.04,
                  k_max: int = 9, alt_min: float = 50.0, max_legs: int = 12) -> list[tuple]:
    """A leveraging chain for ``endgame``, chosen greedily: at each excess
    speed, among the exterior resonances (k + 1):k that exist there, take the
    one on which a far-apsis burn of ``dv_step`` lowers the excess speed
    most, provided the flyby that joins it to the previous leg is feasible.
    Stops at ``vinf_end`` (the last leg is cut to land on it) or when no
    resonance lowers the excess speed further. Returns [(n, m, vinf_after, dv)].
    Greedy, not optimal."""
    V, steps, prev = vinf_start, [], None
    while len(steps) < max_legs and (vinf_end is None or V > vinf_end + 1e-9):
        best = None
        for k in range(1, k_max + 1):
            try:
                leg = leveraging(moon, V, k + 1, k, dv_step)
            except ValueError:
                continue
            if leg["vinf_out"] >= V - 1e-6:
                continue
            if prev is not None and not flyby(moon, V, (prev["pump_out"], prev["crank_out"]),
                                              (leg["pump"], leg["crank"]), alt_min)["feasible"]:
                continue
            if best is None or leg["vinf_out"] < best[1]["vinf_out"]:
                best = (k, leg)
        if best is None:
            break
        k, leg = best
        v_after = leg["vinf_out"]
        if vinf_end is not None and v_after < vinf_end:
            v_after = vinf_end
            try:
                leg = leveraging_to_vinf(moon, V, v_after, k + 1, k)
            except ValueError:
                break
        steps.append((k + 1, k, float(v_after), float(leg["dv"])))
        V, prev = v_after, leg
    return steps


# ------------------------------------------------------- multi-moon tours


def crossing_pump(moon: Moon, vinf: float, radius: float):
    """Pump angle at ``moon`` whose in-plane orbit just touches the planet
    distance ``radius`` (periapsis there when radius < moon.sma, apoapsis
    when above). None when no orbit at this excess speed reaches it. Orbits
    reach an inner radius for larger pump angles and an outer one for smaller."""
    inward = radius < moon.sma
    key = "rp" if inward else "ra"

    def f(pump):
        return vinf_to_orbit(moon, vinf, pump)[key] - radius

    lo, hi = 1e-9, np.pi - 1e-9
    if inward:
        if f(hi) > 0.0:
            return None
    elif f(lo) < 0.0:
        return None
    for _ in range(80):                      # rp and ra both fall as the pump angle grows
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return hi if inward else lo


def _crossing_anomaly(a, e, r):
    """True anomaly in [0, pi] where the orbit (a, e) is at distance r."""
    return float(np.arccos(np.clip((a * (1.0 - e * e) / r - 1.0) / e, -1.0, 1.0)))


def multi_moon_tour(system: MoonSystem, moons, vinf_start: float, period_start: float, *,
                    alt_min: float = 100.0, n_max: int = 8, m_max: int = 8) -> dict:
    """In-plane tour through the moons in ``moons`` (names, in visiting
    order), starting at the first with excess speed ``vinf_start`` on an
    orbit of period ``period_start`` [s].

    At each moon the orbit is pumped with resonant transfers
    (``pump_sequence``) until one more flyby can put the spacecraft on the
    orbit that just touches the next moon's orbit radius; that tangent
    arrival gives the lowest excess speed at the next moon that this moon can
    deliver. Flybys alone keep v_inf at each moon, so v_inf changes only at
    the hand-over between moons.

    The moons' phases are not solved: the transfer leg assumes the next moon
    is at the crossing point when the spacecraft gets there. In a real tour
    this is arranged by choosing among resonances and by small manoeuvres.

    Returns dict(found, legs, total_time, flybys, vinf_final, reason). Each
    leg has kind ("resonance" or "transfer"), moon, label, the orbit (a, e,
    rp, ra, period), v_inf at the flyby that starts it, turn, flyby altitude,
    leg time and cumulative time."""
    names = [m.lower() for m in moons]
    if len(names) < 2:
        raise ValueError("a tour needs at least two moons")
    legs, t, V, period, nfly = [], 0.0, float(vinf_start), float(period_start), 0

    def fail(reason):
        return dict(found=False, legs=legs, total_time=t, flybys=nfly, vinf_final=V, reason=reason)

    for here, there in zip(names[:-1], names[1:]):
        moon, nxt = system[here], system[there]
        if here == there:
            raise ValueError("consecutive moons in a tour must differ")
        inward = nxt.sma < moon.sma
        pump = pump_for_period(moon, V, period)
        if pump is None:
            return fail(f"the {period / 86400.0:.2f} d orbit is not on the v∞ sphere of {moon.name.title()} "
                        f"at {V:.2f} km/s")
        target = crossing_pump(moon, V, nxt.sma * (1.0 - 1e-9 if inward else 1.0 + 1e-9))
        if target is None:
            return fail(f"v∞ = {V:.2f} km/s at {moon.name.title()} is too low to reach {nxt.name.title()}; "
                        "a manoeuvre is needed")
        dmax = max_turn(moon, V, alt_min)
        gap = (target - pump) if inward else (pump - target)      # turn still needed
        if gap > dmax:                                           # hop resonances first
            edge = target - dmax if inward else target + dmax
            p_edge = vinf_to_orbit(moon, V, edge)["period"]
            seq = pump_sequence(moon, V, period, p_edge, alt_min=alt_min, n_max=n_max, m_max=m_max,
                                planet_radius=system.radius)
            if not seq["found"]:
                return fail(f"no chain of resonances at {moon.name.title()} reaches the orbit of "
                            f"{nxt.name.title()}: one flyby turns v∞ by at most {np.degrees(dmax):.2f}°")
            for l in seq["legs"]:
                t += l["time"]
                nfly += 1
                legs.append(dict(kind="resonance", moon=moon.name, label=f"{l['n']}:{l['m']} {moon.name.title()}",
                                 a=l["a"], e=l["e"], rp=l["rp"], ra=l["ra"], period=l["period"], vinf=V,
                                 turn=l["turn"], flyby_altitude=l["flyby_altitude"], time=l["time"], t_cumulative=t))
                pump = l["pump"]
            gap = (target - pump) if inward else (pump - target)
        if gap > 0.0:                                            # last flyby onto the tangent orbit
            fb = flyby(moon, V, (pump, 0.0), (target, 0.0), alt_min)
            turn, alt = fb["turn"], fb["altitude"]
            nfly += 1
            pump = target
        else:                                                    # the orbit already crosses
            turn, alt = 0.0, np.nan
        o = vinf_to_orbit(moon, V, pump)
        th_a, th_b = _crossing_anomaly(o["a"], o["e"], moon.sma), _crossing_anomaly(o["a"], o["e"], nxt.sma)
        tof = _time_between(-th_a, -th_b, o["e"], o["period"]) if inward else \
            _time_between(th_a, th_b, o["e"], o["period"])
        t += tof
        legs.append(dict(kind="transfer", moon=moon.name, label=f"{moon.name.title()} to {nxt.name.title()}",
                         a=o["a"], e=o["e"], rp=o["rp"], ra=o["ra"], period=o["period"], vinf=V, turn=turn,
                         flyby_altitude=alt, time=tof, t_cumulative=t))
        V = orbit_to_vinf(nxt, o["a"], o["e"], outbound=not inward)["vinf"]
        period = o["period"]
    return dict(found=True, legs=legs, total_time=t, flybys=nfly, vinf_final=V, reason="")
