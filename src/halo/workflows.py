"""Whole tasks in one call: design a transfer, scan launch dates, compute a family, compare models.

The pages of the desktop app call these functions; none of them needs the app. Every function takes plain inputs, may
report progress through `progress(str)` and stop early when `cancel()` returns True, and returns plain dicts of numpy
arrays. Units: km, km/s, days; epochs in MJD2000.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import time as _time

import numpy as np

from . import constants as C
from . import spice
from .mga import Body, MGAProblem

PLANETS = ["MERCURY", "VENUS", "EARTH", "MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE"]
J2000 = datetime(2000, 1, 1)


class Cancelled(Exception):
    pass


def _noop(*_a, **_k):
    return False


def mjd2000_to_date(t) -> str:
    return (J2000 + timedelta(days=float(t))).strftime("%Y-%m-%d")


def date_to_mjd2000(s: str) -> float:
    return (datetime.strptime(s.strip()[:10], "%Y-%m-%d") - J2000).total_seconds() / 86400.0


def mjd2000_to_unix(t):
    """Seconds since 1970 (for date axes)."""
    return np.asarray(t, float) * 86400.0 + 946684800.0


# --------------------------------------------------------------- bodies
@dataclass
class Target:
    """A planet or a small body (SBDB), addressed by `key` in sequences."""
    key: str
    name: str
    small: object = None                 # halo.smallbody.SmallBody or None

    @property
    def is_planet(self):
        return self.small is None


@dataclass
class BodySet:
    """Small bodies known to the session, and the ephemeris over all bodies."""
    small: dict = field(default_factory=dict)

    def add(self, t: Target):
        if t.small is not None:
            self.small[t.key] = t.small

    def state(self, key, et):
        et = np.atleast_1d(np.asarray(et, float))
        if key in self.small:
            return self.small[key].state(et)
        name = key if key not in ("MARS", "JUPITER", "SATURN", "URANUS", "NEPTUNE") else key + " BARYCENTER"
        return spice.state(name, et, "SUN", "ECLIPJ2000")

    def source(self):
        return lambda body, et: self.state(body, et)

    def body(self, key) -> Body:
        if key in self.small:
            return Body(key, 1e-9, 1.0, 1.0)
        return Body.planet(key)

    def source_info(self, key):
        """Ephemeris identity of a body (planets: DE440 through SPICE)."""
        if key in self.small:
            return self.small[key].source_info()
        return dict(target=key, source="JPL DE440 (bundled SPICE kernel de440s.bsp)", frame="ECLIPJ2000",
                    time_scale="TDB", coverage=None, digest="de440s")

    def require(self, keys, mjd0, mjd1, what="the design"):
        """Every small body in keys must be covered over [mjd0, mjd1] (with
        margins for the solver); planets are covered by DE440."""
        from .smallbody import CoverageError
        et0, et1 = float(spice.mjd2000_to_et(mjd0)), float(spice.mjd2000_to_et(mjd1))
        for k in dict.fromkeys(keys):
            if k in self.small:
                cov = self.small[k].ephemeris.get("coverage") if self.small[k].use_spk else None
                if cov is not None and (et0 < cov[0] or et1 > cov[1]):
                    raise CoverageError(
                        f"{what} needs {self.small[k].name} from {mjd2000_to_date(mjd0)} to {mjd2000_to_date(mjd1)}; its "
                        f"ephemeris ({self.small[k].ephemeris.get('source')}) covers "
                        f"{spice.et2utc(cov[0], 'ISOC', 0)[:10]} to {spice.et2utc(cov[1], 'ISOC', 0)[:10]}")

    def sma_au(self, key, mjd=None):
        if mjd is None:                                  # inside the ephemeris coverage
            sb = self.small.get(key)
            cov = sb.ephemeris.get("coverage") if sb is not None and sb.use_spk else None
            mjd = float(spice.et_to_mjd2000(0.5 * (cov[0] + cov[1]))) if cov else 9000.0
        x = self.state(key, spice.mjd2000_to_et(mjd))[0]
        r, v = np.linalg.norm(x[:3]), np.linalg.norm(x[3:])
        return 1.0 / (2.0 / r - v * v / C.GM["SUN"]) / C.AU


def neo_catalog() -> list:
    """Bundled near-Earth objects (tools/make_neo_catalog.py): SBDB orbits,
    close approaches and direct launch windows; no network needed."""
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent / "data" / "neo_catalog.json"
    return json.loads(p.read_text(encoding="utf-8"))["targets"] if p.exists() else []


def catalog_target(entry: dict, screening=False) -> Target:
    """Catalogue target on its bundled Horizons ephemeris (SPK), or on the
    SBDB osculating elements with screening=True (or when no kernel is
    bundled)."""
    from pathlib import Path
    from .smallbody import SmallBody
    sb = SmallBody(entry["fullname"], entry["spkid"], dict(entry["elements"]), entry.get("condition_code", ""),
                   entry.get("data_arc", ""), entry.get("kind", "asteroid"), dict(entry.get("phys", {})),
                   des=entry.get("des", ""))
    sb.raw = dict(orbit=dict(orbit_id=entry.get("screening", {}).get("orbit_id"),
                             soln_date=entry.get("screening", {}).get("soln_date")))
    eph = entry.get("ephemeris")
    if eph and not screening:
        k = Path(__file__).resolve().parent / "data" / "spk" / eph["kernel"]
        if k.exists():
            sb.use_spk, sb.spk_id, sb.kernel, sb.ephemeris = True, int(entry["spkid"]), str(k), dict(eph)
    key = (sb.des or sb.spkid).upper().replace(" ", "_")
    return Target(key, entry["name"], sb)


def find_in_catalog(text: str):
    """A small body bundled with Halo, by name or JPL designation."""
    from .route import presets
    t = text.strip().lower()
    for e in neo_catalog() + [p for p in presets().values() if "elements" in p]:
        if t in (e["name"].lower(), e["query"].lower(), e.get("des", "").lower(), e["spkid"].lower()):
            return e
    return None


def resolve_target(text: str, progress=print) -> Target:
    """Planet name, a catalogue NEO (offline), or anything the JPL Small-Body
    Database resolves (needs network the first time)."""
    t = text.strip()
    if t.upper() in PLANETS:
        return Target(t.upper(), t.capitalize())
    e = find_in_catalog(t)
    if e is not None:
        return catalog_target(e)
    from .smallbody import SmallBody
    sb = SmallBody.from_sbdb(t)
    key = (sb.des or sb.spkid or t).upper().replace(" ", "_")
    return Target(key, sb.name, sb)


def orbit_polyline(bodies: BodySet, key, mjd, n=361):
    """One revolution of the osculating heliocentric orbit at mjd (km)."""
    from .propagate import kepler
    x = bodies.state(key, spice.mjd2000_to_et(mjd))[0]
    r, v = np.linalg.norm(x[:3]), np.linalg.norm(x[3:])
    a = 1.0 / (2.0 / r - v * v / C.GM["SUN"])
    if a <= 0:
        dt = np.linspace(-400, 400, n) * C.DAY
    else:
        dt = np.linspace(0.0, 2 * np.pi * np.sqrt(a**3 / C.GM["SUN"]), n)
    rr, _ = kepler(np.tile(x[:3], (n, 1)), np.tile(x[3:], (n, 1)), dt, C.GM["SUN"])
    return np.asarray(rr)


def suggest_tof(bodies: BodySet, seq):
    """Per-leg TOF bounds (days) from the Hohmann time between the bodies'
    semi-major axes; legs that return to the same body get 0.6-2.5 periods."""
    out = []
    for a, b in zip(seq[:-1], seq[1:]):
        a1, a2 = bodies.sma_au(a) * C.AU, bodies.sma_au(b) * C.AU
        if a1 < 0 or a2 < 0:                             # hyperbolic: no Hohmann time
            out.append((60.0, 900.0))
            continue
        if a == b:
            P = 2 * np.pi * np.sqrt(a1**3 / C.GM["SUN"]) / C.DAY
            lo, hi = 0.6 * P, 2.5 * P
        else:
            th = np.pi * np.sqrt(((a1 + a2) / 2) ** 3 / C.GM["SUN"]) / C.DAY
            lo, hi = 0.35 * th, 1.8 * th
        out.append((float(np.clip(round(lo), 20, 6000)), float(np.clip(round(hi), 60, 9000))))
    return out


def moon_transfer_job(mjd0, mjd1, h_moon=100.0, inc_deg=28.5, progress=print, cancel=_noop):
    """Direct transfers to the Moon in a launch window: patched conics over the window, the best five integrated."""
    from . import moon_transfer as M
    e0, e1 = (float(spice.mjd2000_to_et(t)) for t in (mjd0, mjd1))
    progress("searching the launch window")
    found = M.search(e0, e1, inc_deg=inc_deg, h_moon=h_moon)
    out = []
    for k, s in enumerate(found["solutions"]):
        progress(f"integrating transfer {k + 1} of {len(found['solutions'])}")
        cancel()
        s = M.integrate(s)
        g = s["integrated"]
        t = g["t"] if g else np.linspace(0.0, s["tof"], 400)
        et = s["et_dep"] + t
        path = g["path"] if g else M.conic_path(s, t)
        arr = float(et[-1])
        orbit = spice.state("MOON", arr + np.linspace(-13.66, 13.66, 200) * C.DAY, "EARTH", "J2000")[:, :3]
        best = dict(tof=float(t[-1]), h_moon=g["h_moon"] if g else h_moon,
                    **{k_: (g or s)[k_] for k_ in ("c3", "dv_tli", "dv_loi", "total", "vinf")})
        out.append(dict(s, integrated=bool(g), best=best, path=path, path_et=et, states=g["states"] if g else None,
                        path_mjd=spice.et_to_mjd2000(et),
                        moon=spice.state("MOON", et, "EARTH", "J2000")[:, :3], moon_orbit=orbit,
                        launch=spice.et2utc(s["et_dep"], "ISOC", 0)[:16].replace("T", " "),
                        arrival=spice.et2utc(arr, "ISOC", 0)[:16].replace("T", " ")))
    return dict(mode="moon", solutions=out, tof_days=found["tof"] / C.DAY, dep=found["dep"], total=found["total"])


# ------------------------------------------------------------- MGA design
@dataclass
class MGASpec:
    departure: str
    flybys: list
    target: str
    launch: tuple                        # (mjd2000 lo, hi)
    tof: list                            # per leg (lo, hi) days
    encoding: str = "mga-1dsm"           # unpowered flybys + one DSM per leg, or "mga" (powered at periapsis)
    arrival: str = "rendezvous"          # "flyby" | "rendezvous" | "orbit"
    vinf_max: float = 4.0                # launch v_inf limit (km/s)
    rp_target: float = 0.0
    e_target: float = 0.0
    gens: int = 1200                     # generations of the first part of the search
    restarts: int = 4                    # independent searches; their agreement is part of the result
    seed: int = 0
    c3_price: float = 0.06               # onboard Delta-v [km/s] worth 1 km²/s² of launch energy (see mga_cost)
    guess: tuple = ()                    # a known solution (decision vector) the search has to match or beat
    hops: int = 60                       # jumps of the second part, the basin hopping
    rp_max: float = 30.0                 # farthest flyby [radii of the planet]

    @property
    def sequence(self):
        return [self.departure, *self.flybys, self.target]


def mga_problem(spec: MGASpec, bodies: BodySet) -> MGAProblem:
    seq = spec.sequence
    return MGAProblem(seq, t0=tuple(spec.launch), tof=[tuple(t) for t in spec.tof], encoding=spec.encoding,
                      vinf=(0.0, spec.vinf_max), vinf_free=spec.vinf_max,
                      arrival=spec.arrival, rp_target=spec.rp_target, e_target=spec.e_target,
                      flyby_model="periapsis", add_vinf_arr=spec.arrival != "flyby",
                      ephemeris=bodies.source(), bodies=[bodies.body(s) for s in seq], slot=2, rp=(1.1, spec.rp_max))


def mga_cost(prob: MGAProblem, spec: MGASpec):
    """The function minimised: onboard Delta-v plus the launch energy at its price.

    Launch energy is not free: a rocket lifts less mass at a higher C3. On the published curves of large rockets
    the payload falls by about 2 % for each km²/s², which is what 60 m/s of onboard Delta-v costs at a specific
    impulse of 320 s. In the "mga" encoding the launch v_inf is not a variable and only its limit counts.
    """
    if prob.encoding != "mga-1dsm" or not spec.c3_price:
        return prob.fitness
    return lambda X: prob.fitness(X) + spec.c3_price * np.atleast_2d(X)[:, 3] ** 2      # x = [epoch, u, v, v_inf, ...]


def _stop(cancel):
    if cancel():
        raise Cancelled()


def _watch(progress, cancel, label="search"):
    """Callback of `optimise.search`: stops when cancelled and reports every tenth of the work."""
    said = [0]

    def step(share, best):
        _stop(cancel)
        if int(10 * share) > said[0]:
            said[0] = int(10 * share)
            progress(f"{label}: {10 * said[0]} %")
    return step


def _arrive_with_the_last_burn(cost, prob, X, f):
    """A rendezvous some days early, followed by a flight next to the target, costs as much as arriving with that burn. Where
    the search ended with such a flight, end it at the burn: that is the arrival, and the refinement needs it."""
    from .optimise import descend
    lb, ub = prob.bounds()
    X, f = X.copy(), f.copy()
    for i, x in enumerate(X):
        d = prob.decode(x)
        if d["dv_dsm"][-1] <= d["dv_nodes"][-1]:
            continue
        for share in (0.5, 0.2):                                # where on the shorter leg a remaining small manoeuvre starts
            y = np.r_[x[:-2], share, x[-1] * x[-2]]
            y, g = descend(cost, np.clip(y, lb, ub)[None], lb, ub, iters=200)
            if g[0] <= f[i] + 1e-3 and np.subtract(*(prob.decode(y[0])[k][-1] for k in ("dv_dsm", "dv_nodes"))) < 0.0:
                X[i], f[i] = y[0], g[0]
                break
    return X, f


def design_mga(spec: MGASpec, bodies: BodySet, progress=print, cancel=_noop, top=5):
    """Global search (`optimise.search`: differential evolution in slices of the launch window, then basin hopping). Returns
    up to `top` solutions with distinct launch dates, cheapest first, and under "agreement" how many of the independent
    searches (`of`) ended within 10 m/s of the best cost (`agree`)."""
    from .optimise import descend, search
    bodies.require(spec.sequence, spec.launch[0] - 5, spec.launch[1] + sum(t[1] for t in spec.tof) + 5)
    prob = mga_problem(spec, bodies)
    lb, ub = prob.bounds()
    cost = mga_cost(prob, spec)
    progress(f"{'-'.join(prob.sequence)}: building ephemeris table")
    prob.table()
    res = search(cost, lb, ub, runs=spec.restarts, gens=spec.gens, hops=spec.hops, seed=spec.seed, step=_watch(progress, cancel))
    X, f = res.points, res.costs
    if len(spec.guess) == len(lb):
        x, g = descend(cost, np.clip(np.asarray(spec.guess, float), lb, ub)[None], lb, ub)
        X, f = np.vstack([X, x]), np.append(f, g)
    chosen = []
    for i in np.argsort(f, kind="stable"):
        if len(chosen) < top and f[i] < 1e8 and all(abs(X[i, 0] - x[0]) >= 15.0 for x in chosen):
            chosen.append(X[i])
    sols = []
    if chosen:
        x, g = descend(cost, np.array(chosen), lb, ub, iters=200)
        if spec.encoding == "mga-1dsm" and spec.arrival == "rendezvous":
            x, g = _arrive_with_the_last_burn(cost, prob, x, g)
        sols = [mga_solution(prob, x[i]) for i in np.argsort(g, kind="stable")]
    agreement = dict(of=len(res.runs), agree=int(np.sum(res.runs <= min(f) + 0.01)))
    progress(f"{len(sols)} solutions" if sols else "no solution")
    return dict(spec=spec, solutions=sols, agreement=agreement)


def star_search_job(star, bodies: BodySet, *, refine=8, hops=80, progress=print, cancel=_noop):
    """Routes from `halo.star`, the best of them searched again with free dates near those of the grid (`design_mga`).
    Returns rows with the flybys, the refined solution, its MGASpec and its cost, cheapest first."""
    from .optimise import basin_hopping, descend
    from .star import decision_vector, star_search
    grid = star_search(star, progress, cancel, states=bodies.state, sma=lambda b: bodies.sma_au(b) * C.AU)
    rows, routes, done = [], [], 0
    progress(f"{len(grid)} routes and dates on the grid; the best are searched again with free dates")
    first = [q for i, q in enumerate(grid) if q["flybys"] not in [p["flybys"] for p in grid[:i]]]
    for q in first[:refine] + [q for q in grid if q not in first][:refine // 2]:
        _stop(cancel)
        e = q["epochs"]
        tof = []
        for a, b in zip(e[:-1], e[1:]):
            w = max(30.0, 0.08 * (b - a))
            tof.append((max(b - a - w, 20.0), b - a + w))
        lo, hi = max(e[0] - 25.0, star.launch[0]), min(e[0] + 25.0, star.launch[1])
        spec = MGASpec(star.departure, list(q["flybys"]), star.target, (lo, hi if hi > lo else lo + 1.0), tof, arrival=star.arrival,
                       vinf_max=star.vinf_max, rp_target=star.rp_target, e_target=star.e_target, c3_price=star.c3_price,
                       rp_max=200.0 if any(C.RADIUS[b] > 2e4 for b in q["flybys"]) else 30.0)
        prob = mga_problem(spec, bodies)
        cost, (lb, ub) = mga_cost(prob, spec), prob.bounds()
        x, f = descend(cost, np.clip(decision_vector(q, prob), lb, ub)[None], lb, ub)
        x, f = basin_hopping(cost, np.repeat(x, 4, axis=0), np.repeat(f, 4), lb, ub, hops=hops, seed=0)
        x, f = descend(cost, x[[int(np.argmin(f))]], lb, ub, iters=200)
        done += 1
        if f[0] < 1e8:
            sol = mga_solution(prob, x[0])
            spec.guess = tuple(float(v) for v in x[0])
            if sol["tof_days"] > star.tof_max + 30:
                continue
            rows.append(dict(flybys=list(q["flybys"]), solution=sol, spec=spec, cost=sol["dv_total"] + star.c3_price * sol["c3"],
                             grid=q))
            progress(f"{'-'.join(spec.sequence)}: {sol['launch_date'][:10]}, {sol['dv_total'] * 1000:,.0f} m/s on board, "
                     f"C3 {sol['c3']:.1f} km²/s²")
    rows.sort(key=lambda r: r["cost"])
    best = []
    for q in rows:                                              # one row for each route and launch month
        if all(q["flybys"] != b["flybys"] or abs(q["solution"]["launch_mjd"] - b["solution"]["launch_mjd"]) > 20 for b in best):
            best.append(q)
    if not best:
        progress("no route in this launch window: allow a higher launch v∞, more flybys or a longer flight")
    for q in best:
        q["solution"]["spec"] = q["spec"]
    return dict(mode="star", rows=best, solutions=[q["solution"] for q in best], spec=best[0]["spec"] if best else None, tried=done,
                grid=len(grid), star=star)


def mga_solution(prob: MGAProblem, x) -> dict:
    """Decoded solution: nodes (flyby geometry), legs (polylines), budget."""
    d = prob.decode(x)
    tr = prob.to_trajectory(x)
    segs = tr.ordered() if tr.is_chain() else tr.segments
    n = len(prob.sequence)
    nodes = []
    for k, (key, ep) in enumerate(zip(prob.sequence, d["epochs"])):
        b = prob.bodies[k]
        vi, vo = d["v_in"][k] - d["v_planet"][k], d["v_out"][k] - d["v_planet"][k]
        turn = (np.degrees(np.arccos(np.clip(vi @ vo / (np.linalg.norm(vi) * np.linalg.norm(vo)), -1, 1)))
                if 0 < k < n - 1 else 0.0)
        rp = float(d["rp"][k])
        node = dict(body=key, mjd=float(ep), date=mjd2000_to_date(ep), vinf_in=float(d["vinf_in"][k]),
                    vinf_out=float(d["vinf_out"][k]), dv=float(d["dv_nodes"][k]), turn_deg=float(turn),
                    kind="launch" if k == 0 else ("arrival" if k == n - 1 else "flyby"))
        node.update(r_planet=np.asarray(d["r"][k], float), v_planet=np.asarray(d["v_planet"][k], float),
                    vinf_vec_in=vi, vinf_vec_out=vo)
        if node["kind"] == "flyby":
            node.update(rp=rp, altitude=rp - b.radius, radius=b.radius, mu=b.mu, safe=rp >= b.safe_radius - 1e-6,
                        safe_radius=b.safe_radius,
                        v_in_rel=vi, v_out_rel=vo, bplane=d["bplane"][k])
        nodes.append(node)
    dsm = []
    if prob.encoding == "mga-1dsm":
        for k in range(n - 1):
            dsm.append(dict(leg=k, mjd=float(d["t_dsm"][k]), date=mjd2000_to_date(d["t_dsm"][k]),
                            dv=float(d["dv_dsm"][k]), r=d["r_dsm"][k]))
    # one polyline per leg (MGA-1DSM legs have two arcs: before and after the DSM)
    per = max(1, len(segs) // (n - 1)) if len(segs) % (n - 1) == 0 else 1
    legs = [np.vstack([s.samples[:, 1:4] for s in segs[k:k + per]]) for k in range(0, len(segs), per)]
    arcs = [dict(et=np.asarray(s_.samples[:, 0], float), x=np.asarray(s_.samples[:, 1:7], float), kind=s_.kind,
                 leg=k // per) for k, s_ in enumerate(segs)]
    leg_t = [spice.et_to_mjd2000(np.concatenate([s.samples[:, 0] for s in segs[k:k + per]]))
             for k in range(0, len(segs), per)]
    launch_vinf = float(d["vinf_out"][0])
    arr = nodes[-1]
    return dict(x=np.asarray(x, float), sequence=list(prob.sequence), encoding=prob.encoding, dv_total=float(d["f"]),
                c3=launch_vinf**2, launch_vinf=launch_vinf, launch_date=nodes[0]["date"], launch_mjd=nodes[0]["mjd"],
                arrival_date=arr["date"], arrival_mjd=arr["mjd"], tof_days=float(d["epochs"][-1] - d["epochs"][0]),
                arrival_vinf=arr["vinf_in"], nodes=nodes, dsm=dsm, legs=legs, leg_t=leg_t, arcs=arcs, epochs=np.asarray(d["epochs"]),
                ok=bool(d["ok"]) and all(nd.get("safe", True) for nd in nodes))


def flyby_hyperbola(node, n=200):
    """Planet-centred flyby path in its plane (km): incoming and outgoing
    branches of the hyperbolae through the periapsis (powered flybys change
    the energy at periapsis)."""
    mu, rp = node["mu"], node["rp"]
    pts = []
    for vinf, sgn in ((node["vinf_in"], -1), (node["vinf_out"], 1)):
        e = 1 + rp * vinf**2 / mu
        p = rp * (1 + e)
        nu_max = np.arccos(-1 / e) * 0.97
        nu = np.linspace(0, sgn * nu_max, n)
        r = p / (1 + e * np.cos(nu))
        pts.append(np.c_[r * np.cos(nu), r * np.sin(nu)])
    return pts[0][::-1], pts[1]


# ---------------------------------------------------------------- CR3BP
def cr3bp_model(system: str):
    from .models import CR3BP
    return CR3BP.system(system)


COLLINEAR = {"lyapunov": "Planar Lyapunov", "halo-N": "Northern halo", "halo-S": "Southern halo", "vertical": "Vertical"}


def family_places(system):
    """What the periodic orbits of a system are about: the libration points and the smaller primary."""
    points = ["L1", "L2", "L3"] + (["L4", "L5"] if system == "earth-moon" else [])
    return points + [cr3bp_model(system).primaries[1].title()]


def family_choices(system, place):
    """{kind: name} of the families about one of `family_places`; `kind` is the input of `family`."""
    from . import special_orbits
    out = dict(COLLINEAR) if place in ("L1", "L2", "L3") else {} if place in ("L4", "L5") else {"dro": "Distant retrograde (DRO)"}
    if system == "earth-moon":
        out.update({k: special_orbits.entry(k)["name"] for k in special_orbits.names(place, periodic=True)})
    return out


def family_title(system, place, kind):
    """Name of a family with its point: “L2 southern halo”, “Distant retrograde (DRO)”."""
    from . import special_orbits
    if kind in special_orbits.load():
        return special_orbits.title(kind)
    name = {"lyapunov": "planar Lyapunov", "halo-N": "northern halo", "halo-S": "southern halo", "vertical": "vertical"}.get(kind)
    return f"{place} {name}" if name else family_choices(system, place)[kind]


def family(system, point="L1", kind="lyapunov", n=60, progress=print):
    """Periodic-orbit family: lyapunov, halo-N, halo-S, vertical, dro, or a key of `special_orbits`, which belongs to one point."""
    from . import cr3bp, special_orbits
    if kind in special_orbits.load() or kind in special_orbits.RENAMED:
        if system != "earth-moon":
            raise ValueError(f"The family “{kind}” is stored for the Earth–Moon system only.")
        return special_orbits.family(kind)
    m = cr3bp_model(system)
    progress(f"{system} {point} {kind}: continuing {n} members")
    if kind == "lyapunov":
        return cr3bp.lyapunov_family(m, point, n=n)
    if kind.startswith("halo"):
        for k in (max(60, n), 200):                          # the bifurcation may lie further along
            ly = cr3bp.lyapunov_family(m, point, n=k)
            if any("tangent" in b[1] for b in ly.bifurcations):
                break
        return cr3bp.halo_family(m, point, from_family=ly, branch=kind[-1], n=n)
    if kind == "vertical":
        return cr3bp.continue_family(m, cr3bp.vertical_seed(m, point), n=n)
    if kind == "dro":
        return cr3bp.continue_family(m, cr3bp.dro_seed(m), n=n)
    raise ValueError(kind)


def family_through(po, n=60, progress=print):
    """The family of a symmetric orbit, followed to both sides of it: {family, member}."""
    from . import cr3bp
    progress(f"continuing the family of the orbit with C = {po.jacobi:.6f}")
    sides = [cr3bp.continue_family(po.model, po, n=n // 2 + 1, direction=np.array([0.0, 0.0, 0.0, s])).orbits for s in (-1.0, 1.0)]
    fam = cr3bp.OrbitFamily(po.model, po.family, sides[0][:0:-1] + sides[1])
    cr3bp.detect_bifurcations(fam)
    return dict(family=fam, member=len(sides[0]) - 1)


def lagrange_points(m):
    """{name: (x, y)} in the rotating frame."""
    out = {}
    for k, v in m.lagrange_points().items():
        v = np.atleast_1d(np.asarray(v, float))
        out[k] = (float(v[0]), float(v[1]) if v.size > 1 else 0.0)
    return out


def manifold_tubes(po, *, stable=False, unstable=True, branches=(1, -1), n_traj=60, t_max=4.0, progress=print,
                   cancel=_noop):
    """Invariant-manifold tubes of a periodic orbit for plotting: dense arcs
    (rotating frame, model units) per (stable/unstable, branch)."""
    from . import cr3bp
    out = []
    ts = np.linspace(0, 1, 160)
    for st in ([True] if stable else []) + ([False] if unstable else []):
        for br in branches:
            if cancel():
                raise Cancelled()
            W = cr3bp.manifold(po, stable=st, branch=br, n=n_traj, t_max=t_max)
            arcs = [_dense(po.model, W.seeds[i], W.result.tf[i], ts) for i in range(len(W.seeds))
                    if np.isfinite(W.result.tf[i]) and W.result.tf[i] != 0]
            out.append(dict(stable=st, branch=br, arcs=arcs))
            progress(f"{'stable' if st else 'unstable'} branch {br:+d}: {len(arcs)} arcs")
    return out


def _dense(m, x0, tf, ts):
    from .propagate import propagate
    return propagate(m, x0, 0.0, tf, t_eval=ts * tf).x


def zero_velocity(m, Cj, xlim, ylim, n=300):
    from . import cr3bp
    return cr3bp.zero_velocity_grid(m, Cj, xlim=xlim, ylim=ylim, n=n)


# ------------------------------------------------------------------- export
def export_mga(spec: MGASpec, bodies: BodySet, x, path, fmt="oem", progress=print):
    """Write an MGA solution as a CCSDS OEM (heliocentric, ECLIPJ2000 states)
    or as an SPK file. Returns the path written."""
    from pathlib import Path
    from . import export
    prob = mga_problem(spec, bodies)
    tr = prob.to_trajectory(np.asarray(x, float))
    path = Path(path)
    if fmt == "spk":
        return str(export.trajectory_to_spk(tr, path.with_suffix(".bsp")))
    segs = tr.ordered() if tr.is_chain() else tr.segments
    et = np.concatenate([s.model.et(s.samples[:, 0]) if hasattr(s.model, "et") else s.samples[:, 0] for s in segs])
    X = np.vstack([s.model.to_dim(s.samples[:, 1:7]) for s in segs])
    keep = np.r_[True, np.diff(et) > 1e-6]
    # the transfer is computed in ECLIPJ2000; OEM gets mean equator and equinox of J2000 (EME2000)
    import spiceypy as sp
    src_frame = getattr(segs[0].model, "frame", "ECLIPJ2000")
    R = np.asarray(sp.pxform(src_frame, "J2000", 0.0))
    X = np.c_[X[:, :3] @ R.T, X[:, 3:6] @ R.T]
    out = export.write_oem(path.with_suffix(".oem"), et[keep], X[keep], center="SUN", frame="EME2000")
    progress(f"wrote {out}")
    return str(out)


def export_path(et, states, path, fmt="oem", progress=print):
    """Write a geocentric J2000 path (a transfer to the Moon) as a CCSDS OEM or as an SPK file."""
    from pathlib import Path
    from . import export
    if fmt == "spk":
        path = Path(path).with_suffix(".bsp")
        export.write_spk(path, -999001, 399, "J2000", et, states)
        return str(path)
    return str(export.write_oem(Path(path).with_suffix(".oem"), et, states, center="EARTH", frame="EME2000"))


# ------------------------------------------------------------- animation
def transfer_animation(sol, bodies: BodySet, n=1500, extra=("EARTH",)):
    """Time-tagged frames of a transfer: spacecraft (interpolated along the
    propagated legs) and the bodies on their ephemerides (km, ECLIPJ2000)."""
    tt = np.concatenate(sol["leg_t"])
    rr = np.vstack(sol["legs"])
    tt, idx = np.unique(tt, return_index=True)
    rr = rr[idx]
    T = np.linspace(tt[0], tt[-1], n)
    sc = np.column_stack([np.interp(T, tt, rr[:, i]) for i in range(3)])
    et = spice.mjd2000_to_et(T)
    keys = list(dict.fromkeys([*sol["sequence"], *extra]))
    pos = {k: bodies.state(k, et)[:, :3] for k in keys}
    # between legs (stay at a target) the spacecraft moves with the body
    for a, b in zip(sol["leg_t"][:-1], sol["leg_t"][1:]):
        if b[0] - a[-1] > 0.5:
            nd = min(sol["nodes"], key=lambda q: abs(q["mjd"] - a[-1]))
            gap = (T > a[-1]) & (T < b[0])
            sc[gap] = pos[nd["body"]][gap]
    events = [(nd["mjd"], nd["body"], nd["kind"]) for nd in sol["nodes"]]
    events += [(d["mjd"], "DSM", f"{d['dv'] * 1000:.0f} m/s") for d in sol.get("dsm", []) if d["dv"] > 1e-3]
    return dict(t=T, sc=sc, bodies=pos, events=sorted(events, key=lambda e: e[0]))


def flyby_path(node, n=900, r_max=None):
    """The flyby in 3D (planet-centred, ECLIPJ2000 axes, km) from the
    solution's v_inf vectors and periapsis: incoming and outgoing hyperbolic
    branches joined at periapsis, sampled uniformly in time (seconds from
    periapsis). Powered flybys change v_inf (and the hyperbola) at periapsis."""
    mu, rp, R = node["mu"], node["rp"], node["radius"]
    vi, vo = np.asarray(node["v_in_rel"], float), np.asarray(node["v_out_rel"], float)
    Vi, Vo = np.linalg.norm(vi), np.linalg.norm(vo)
    ui, uo = vi / Vi, vo / Vo
    ei, eo = 1 + rp * Vi**2 / mu, 1 + rp * Vo**2 / mu
    si, so = np.sqrt(ei**2 - 1), np.sqrt(eo**2 - 1)
    ey = ei * ui + eo * uo
    ey /= np.linalg.norm(ey)
    ex = ei * ui - si * ey
    ex -= (ex @ ey) * ey
    ex /= np.linalg.norm(ex)
    ez = np.cross(ex, ey)
    r_max = r_max or max(40 * R, 10 * rp)

    def branch(V, e):
        a = mu / V**2
        N = np.sqrt(a**3 / mu)
        Hm = np.arccosh(max((r_max / a + 1) / e, 1.0 + 1e-9))
        return a, N, N * (e * np.sinh(Hm) - Hm)

    ai, Ni, tmi = branch(Vi, ei)
    ao, No, tmo = branch(Vo, eo)
    t = np.linspace(-tmi, tmo, n)
    t = np.union1d(t, [0.0])
    r = np.zeros((t.size, 3))
    v = np.zeros((t.size, 3))
    for j, tj in enumerate(t):
        a, N, e = (ai, Ni, ei) if tj < 0 else (ao, No, eo)
        Mh = tj / N
        H = np.arcsinh(Mh / e)
        for _ in range(50):
            dH = (e * np.sinh(H) - H - Mh) / (e * np.cosh(H) - 1)
            H -= dH
            if abs(dH) < 1e-14:
                break
        x, y = a * (e - np.cosh(H)), a * np.sqrt(e * e - 1) * np.sinh(H)
        Hd = 1.0 / (N * (e * np.cosh(H) - 1))
        vx, vy = -a * np.sinh(H) * Hd, a * np.sqrt(e * e - 1) * np.cosh(H) * Hd
        r[j] = x * ex + y * ey
        v[j] = vx * ex + vy * ey
    rpl = np.asarray(node.get("r_planet", np.zeros(3)), float)
    vpl = np.asarray(node.get("v_planet", np.zeros(3)), float)
    return dict(t=t, r=r, v=v, altitude=np.linalg.norm(r, axis=1) - R, speed=np.linalg.norm(v, axis=1),
                ex=ex, ey=ey, ez=ez, periapsis=rp * ex, r_max=r_max, radius=R,
                sun_dir=-rpl / np.linalg.norm(rpl) if rpl.any() else None,
                planet_vel_dir=vpl / np.linalg.norm(vpl) if vpl.any() else None)


# ------------------------------------------------------------- lunar flyby
def lunar_flyby(sol, mode="departure", r_leo=None, progress=print, cancel=_noop):
    """Lunar gravity assist at Earth departure (from LEO), or before an Earth
    capture into LEO (mode "return": the time-reversed departure problem,
    with the Moon's motion reflected about the arrival epoch). Patched
    conics, Earth-centred; halo.departure.lga_departure. Returns the Moon
    flyby as a flyby node, the Delta-v against the direct burn, and
    geocentric paths for the animation."""
    import spiceypy as sp
    from . import departure as D
    from .mga import bplane
    from .propagate import kepler
    r_leo = r_leo or C.RADIUS["EARTH"] + 200.0
    Rm = np.asarray(sp.pxform("ECLIPJ2000", "J2000", 0.0))
    if mode == "departure":
        nd = sol["nodes"][0]
        vinf = Rm @ np.asarray(nd["vinf_vec_out"], float)
        et0 = float(spice.mjd2000_to_et(nd["mjd"]))
        moon = None
    else:
        nd = sol["nodes"][-1]
        vinf = -(Rm @ np.asarray(nd["vinf_vec_in"], float))
        et0 = float(spice.mjd2000_to_et(nd["mjd"]))

        def moon(t):
            t = np.atleast_1d(np.asarray(t, float))
            s_ = np.atleast_2d(spice.state("MOON", 2 * et0 - t, "EARTH", "J2000")).copy()
            s_[:, 3:] *= -1
            return s_
    progress(f"lunar flyby ({mode}): searching flyby epoch, trans-lunar energy and plane")
    # departure: flyby before the heliocentric leg starts; return (reversed time): flyby after it ends
    res = D.lga_departure(vinf, et0, r_leo=r_leo, moon_state=moon, before_only=True)
    info = res["lga"]
    if info is None:                                       # no candidate passed the reconstruction: direct only
        rej = [dict(reason=r_.get("reason")) for r_ in res.get("rejected", [])]
        return dict(mode=mode, ok=False, direct_dv=res["direct_dv"], rejected=rej)
    tf = info["et_flyby"]
    sM = np.atleast_2d(moon(tf) if moon else spice.state("MOON", tf, "EARTH", "J2000"))[0]
    rM, vM = sM[:3], sM[3:]
    vin = D._tli_velocity_at(rM, info["C3_tli"], info["psi"], r_leo)
    vout = np.asarray(info["v_out"], float)
    # trans-lunar arc back to perigee, escape arc forward (reversed-problem time)
    h = np.cross(rM, vin)
    ev = np.cross(vin, h) / D.MU_E - rM / np.linalg.norm(rM)
    e = np.linalg.norm(ev)
    a = -D.MU_E / info["C3_tli"]
    cE = (1 - np.linalg.norm(rM) / a) / e
    E = np.arccos(np.clip(cE, -1, 1))
    tp = np.sqrt(a**3 / D.MU_E) * (E - e * np.sin(E))
    t1 = np.linspace(-tp, 0.0, 400)
    r1, v1 = kepler(np.tile(rM, (t1.size, 1)), np.tile(vin, (t1.size, 1)), t1, D.MU_E)
    t2 = np.linspace(0.0, 8 * C.DAY, 400)[1:]
    r2, v2 = kepler(np.tile(rM, (t2.size, 1)), np.tile(vout, (t2.size, 1)), t2, D.MU_E)
    tt = np.r_[t1, t2] + tf
    rr = np.vstack([r1, r2])
    vv = np.vstack([v1, v2])
    wi, wo = vin - vM, vout - vM
    if mode == "return":                       # back to physical time and velocities
        tf_real = 2 * et0 - tf
        tt = (2 * et0 - tt)[::-1]
        rr = rr[::-1]
        vv = -vv[::-1]
        wi, wo = -wo, -wi
        tf = tf_real
    moon_path = np.atleast_2d(spice.state("MOON", tt, "EARTH", "J2000"))[:, :3]
    # display in ECLIPJ2000 (same axes as the heliocentric views)
    rr, vv, moon_path = rr @ Rm, vv @ Rm, moon_path @ Rm
    wi, wo = Rm.T @ wi, Rm.T @ wo
    rp = float(info["rp_moon"])
    turn = float(np.degrees(np.arccos(np.clip(wi @ wo / (np.linalg.norm(wi) * np.linalg.norm(wo)), -1, 1))))
    node = dict(body="MOON", kind="flyby", mjd=float(spice.et_to_mjd2000(tf)), date=mjd2000_to_date(spice.et_to_mjd2000(tf)),
                vinf_in=float(np.linalg.norm(wi)), vinf_out=float(np.linalg.norm(wo)), dv=float(info["dv_flyby"]),
                turn_deg=turn, rp=rp, altitude=rp - C.RADIUS["MOON"], radius=C.RADIUS["MOON"], mu=D.MU_M,
                safe=rp >= C.RADIUS["MOON"] + 100.0 - 1e-6, safe_radius=C.RADIUS["MOON"] + 100.0, v_in_rel=wi, v_out_rel=wo, bplane=bplane(wi, wo, D.MU_M),
                r_planet=np.zeros(3), v_planet=np.zeros(3))
    ver = _lunar_path_check(info["verification"], mode, rr, vv, r_leo, nd)
    # timeline: perigee burn (injection or capture), lunar flyby, heliocentric node
    t_peri = float(tt[0] if mode == "departure" else tt[-1])
    timeline = dict(perigee_epoch=t_peri, flyby_epoch=float(tf), node_epoch=et0,
                    perigee_date=mjd2000_to_date(spice.et_to_mjd2000(t_peri)),
                    geocentric_days=float(abs(tf - t_peri) / C.DAY),
                    ordered=bool(t_peri < tf <= et0 + 1.0) if mode == "departure" else bool(et0 - 1.0 <= tf < t_peri))
    return dict(mode=mode, ok=ver["ok"], node=node, direct_dv=float(res["direct_dv"]), total_dv=float(info["total_dv"]),
                dv_leo=float(info["dv_tli"]), saving=float(info["saving"]), c3_tli=float(info["C3_tli"]),
                path_t=spice.et_to_mjd2000(tt), path=rr, path_v=vv, moon_path=moon_path, r_leo=r_leo,
                verification=ver, timeline=timeline)


def _lunar_path_check(ver, mode, rr, vv, r_leo, nd):
    """The candidate's reconstruction (lga_departure) plus the physical-time
    geocentric path: it starts (departure) or ends (capture) on the LEO circle,
    and its asymptote is the heliocentric leg's v_inf vector (ECLIPJ2000)."""
    from .departure import vinf_of
    out = dict(ver)
    mu = C.GM["EARTH"]
    if mode == "departure":
        out["leo_radius_error_km"] = float(abs(np.linalg.norm(rr[0]) - r_leo))
        a = vinf_of(rr[-1], vv[-1], mu)
        out["path_asymptote_error_kms"] = float(np.linalg.norm(a - nd["vinf_vec_out"])) if a is not None else np.inf
    else:
        out["leo_radius_error_km"] = float(abs(np.linalg.norm(rr[-1]) - r_leo))
        a = vinf_of(rr[0], -vv[0], mu)
        out["path_asymptote_error_kms"] = float(np.linalg.norm(-a - nd["vinf_vec_in"])) if a is not None else np.inf
    out["ok"] = bool(ver["ok"] and out["leo_radius_error_km"] < 1.0 and out["path_asymptote_error_kms"] < 1e-6)
    return out


# ------------------------------------------------------------- sample return
def _return_problems(target, bodies: BodySet, t0, tof, vinf_dep_max):
    common = dict(t0=tuple(t0), tof=[tuple(tof)], encoding="mga-1dsm", vinf=(0.0, vinf_dep_max), add_vinf_dep=True,
                  arrival="flyby", flyby_model="periapsis", ephemeris=bodies.source(),
                  bodies=[bodies.body(target), bodies.body("EARTH")], slot=2)
    return (MGAProblem([target, "EARTH"], add_vinf_arr=False, **common),
            MGAProblem([target, "EARTH"], add_vinf_arr=True, **common))


def design_sample_return(target, bodies: BodySet, launch, tof_out, *, stay=(30.0, 500.0), tof_ret=None,
                         vinf_launch=4.0, vinf_dep_max=3.0, vinf_entry_max=6.0, gens=1200, restarts=4, hops=60, top=3,
                         progress=print, cancel=_noop):
    """Earth -> target (rendezvous), stay, target -> Earth (direct entry).
    Outbound: the MGA design with rendezvous; return: departure impulse from
    the target (v_inf counted) + DSM, arrival v_inf limited to vinf_entry_max
    (penalty), for each of the best outbound solutions."""
    from .optimise import search
    tof_r = tof_ret or suggest_tof(bodies, [target, "EARTH"])[0]
    bodies.require([target], launch[0] - 5, launch[1] + tof_out[1] + stay[1] + tof_r[1] + 5,
                   "the sample return (outbound, stay and return)")
    spec = MGASpec("EARTH", [], target, tuple(launch), [tuple(tof_out)], arrival="rendezvous", vinf_max=vinf_launch,
                   gens=gens, restarts=restarts, hops=hops)
    out = design_mga(spec, bodies, progress=progress, cancel=cancel, top=top)
    tof_ret = tof_ret or suggest_tof(bodies, [target, "EARTH"])[0]
    missions = []
    for k, so in enumerate(out["solutions"]):
        if cancel():
            raise Cancelled()
        arr = so["arrival_mjd"]
        A, B = _return_problems(target, bodies, (arr + stay[0], arr + stay[1]), tof_ret, vinf_dep_max)

        def f(X, A=A, B=B):
            fa, fb = A.fitness(X), B.fitness(X)
            return fa + 10.0 * np.maximum(0.0, (fb - fa) - vinf_entry_max)
        lb, ub = A.bounds()
        si = mga_solution(A, search(f, lb, ub, runs=1, gens=gens, hops=hops // 2, step=lambda *_: _stop(cancel)).x)
        missions.append(combine_sample_return(so, si, spec))
        missions[-1]["return_problem"] = dict(t0=(arr + stay[0], arr + stay[1]), tof=tuple(tof_ret),
                                              vinf_dep_max=vinf_dep_max, x_return=si["x"])
        progress(f"sample return {k + 1}/{len(out['solutions'])}: {missions[-1]['dv_total']:.3f} km/s, "
                 f"entry v_inf {si['arrival_vinf']:.2f} km/s")
    missions.sort(key=lambda m: m["dv_total"] + 10 * max(0.0, m["entry_vinf"] - vinf_entry_max))
    return dict(spec=spec, solutions=missions, sample_return=True, agreement=out["agreement"])


def combine_sample_return(so, si, spec):
    no = [dict(n) for n in so["nodes"]]
    ni = [dict(n) for n in si["nodes"]]
    no[-1]["kind"] = "rendezvous"
    ni[0]["kind"] = "target departure"
    ni[-1]["kind"] = "earth return"
    vinf_e = si["arrival_vinf"]
    entry = float(np.sqrt(vinf_e**2 + 2 * C.GM["EARTH"] / (C.RADIUS["EARTH"] + 125.0)))
    return dict(x=so["x"], x_return=si["x"], sequence=[*so["sequence"], "EARTH"], encoding=so["encoding"],
                dv_total=so["dv_total"] + si["dv_total"], c3=so["c3"], launch_vinf=so["launch_vinf"],
                launch_date=so["launch_date"], launch_mjd=so["launch_mjd"], arrival_date=ni[-1]["date"],
                arrival_mjd=ni[-1]["mjd"], tof_days=ni[-1]["mjd"] - so["launch_mjd"], arrival_vinf=vinf_e,
                entry_vinf=vinf_e, entry_speed=entry, stay_days=ni[0]["mjd"] - no[-1]["mjd"],
                nodes=no + ni, dsm=so["dsm"] + si["dsm"], legs=so["legs"] + si["legs"],
                leg_t=so["leg_t"] + si["leg_t"], epochs=np.r_[so["epochs"], si["epochs"]],
                arcs=so["arcs"] + [dict(a, leg=a["leg"] + len(so["legs"])) for a in si["arcs"]],
                ok=so["ok"] and si["ok"], outbound=so, inbound=si, mission="sample return")


# ------------------------------------------------------- launch window and trade-off
def _each(progress, cancel, label):
    watch = _watch(progress, cancel, label)
    return lambda share: watch(share, None)


def launch_window_scan(spec: MGASpec, bodies: BodySet, *, bin_days=15.0, progress=print, cancel=_noop):
    """Best Delta-v for each launch-date bin of the window (the launch
    period): the window is cut into bins of about bin_days and the problem is
    optimised with the launch epoch restricted to each bin."""
    from .optimise import search_each
    bodies.require(spec.sequence, spec.launch[0] - 5, spec.launch[1] + sum(t[1] for t in spec.tof) + 5)
    prob = mga_problem(spec, bodies)
    lb, ub = prob.bounds()
    cost = mga_cost(prob, spec)
    prob.table()
    lo, hi = spec.launch
    n = int(np.clip(np.ceil((hi - lo) / bin_days), 3, 60))
    edges = np.linspace(lo, hi, n + 1)
    lk, uk = np.tile(lb, (n, 1)), np.tile(ub, (n, 1))
    lk[:, 0], uk[:, 0] = edges[:-1], edges[1:]
    X, _ = search_each(lambda x, k: cost(x), lk, uk, starts=max(2, spec.restarts), gens=max(200, spec.gens // 3), hops=spec.hops // 3,
                       seed=spec.seed, step=_each(progress, cancel, f"{n} launch periods"))
    sols = [mga_solution(prob, x) for x in X]
    for k, sol in enumerate(sols):
        sol["bin"] = (float(edges[k]), float(edges[k + 1]))
    return dict(spec=spec, solutions=sols, mode="window", edges=edges)


def vary_transfer(spec: MGASpec, bodies, x, var, values, progress=print, cancel=_noop):
    """The solution x followed as one input moves away from its value: at each value the others are optimised again.

    var: "launch" (MJD2000), "tof" (days, last leg) or "vinf_max" (km/s). Starts at the value of x and goes both ways,
    each step from the solution before it."""
    from dataclasses import replace

    from .optimise import polish
    values = np.asarray(values, float)
    x = np.asarray(x, float)
    span = max(400.0, sum(t[1] for t in spec.tof))
    lo, hi = (min(spec.launch[0], values[0]), max(spec.launch[1], values[-1])) if var == "launch" else spec.launch
    tof = list(spec.tof)
    if var == "tof":
        tof[-1] = (min(tof[-1][0], values[0]), max(tof[-1][1], values[-1]))
    wide = replace(spec, launch=(lo, hi), tof=tof, vinf_max=max(spec.vinf_max, values[-1]) if var == "vinf_max" else spec.vinf_max)
    bodies.require(spec.sequence, lo - 5, hi + span + 5)
    prob = mga_problem(wide, bodies)
    lb0, ub0 = prob.bounds()
    base = prob.decode(x)
    now = dict(launch=x[0], tof=float(np.diff(base["epochs"])[-1]), vinf_max=float(base["vinf_out"][0]))[var]
    # the element of x that holds the flight time of the last leg
    k_tof = next(k for k in range(len(x) - 1, -1, -1) if abs(x[k] - np.diff(base["epochs"])[-1]) < 1e-6) if var == "tof" else 0
    cost = mga_cost(prob, spec)
    out = {k: np.full(len(values), np.nan) for k in ("dv", "c3", "vinf_arr", "tof")}
    order = [np.flatnonzero(values >= now), np.flatnonzero(values < now)[::-1]]
    done = 0
    for idx in order:
        z = x.copy()
        for i in idx:
            if cancel():
                raise Cancelled()
            lb, ub = lb0.copy(), ub0.copy()
            k = {"launch": 0, "tof": k_tof, "vinf_max": 3}[var]
            if var == "vinf_max":
                ub[k] = values[i]
            else:
                lb[k], ub[k] = values[i] - 1e-3, values[i] + 1e-3
            best = None
            for start in (z, x):
                r = polish(cost, np.clip(start, lb, ub), lb, ub)
                if best is None or r.f < best.f:
                    best = r
            z = best.x
            d = prob.decode(z)
            if best.f < 1e6:
                out["dv"][i], out["c3"][i] = float(prob.fitness(z[None])[0]), float(d["vinf_out"][0]) ** 2
                out["vinf_arr"][i], out["tof"][i] = float(d["vinf_in"][-1]), float(d["epochs"][-1] - d["epochs"][0])
            done += 1
            progress(f"vary {done}/{len(values)}")
    return dict(values=values, outputs=out)


def vary_moon(et_dep, tof, h_moon, inc_deg, var, values, progress=print):
    """Patched-conic transfer to the Moon as the flight time [days], the perilune altitude or the inclination changes;
    the arrival stays."""
    from . import moon_transfer as M
    values = np.asarray(values, float)
    out = {k: np.full(len(values), np.nan) for k in ("total", "dv_loi", "dv_tli", "c3")}
    arr = et_dep + tof
    for i, v in enumerate(values):
        kw = dict(tof=tof, h_moon=h_moon, inc_deg=inc_deg)
        kw[{"tof": "tof", "h_moon": "h_moon", "inc": "inc_deg"}[var]] = v * C.DAY if var == "tof" else v
        s = [q for q in (M.transfer(arr, kw["tof"], h_moon=kw["h_moon"], inc_deg=kw["inc_deg"], node=n) for n in (1, -1)) if q]
        if s:
            b = min(s, key=lambda q: q["total"])
            for k in out:
                out[k][i] = b[k]
    return dict(values=values, outputs=out)


def vary_tour(planet, moon, vinf, alt, p0, p1, var, values, progress=print):
    """Resonance hopping as one of its inputs changes."""
    from . import tours
    sysm = tours.MoonSystem.system(planet)
    m = sysm[moon]
    values = np.asarray(values, float)
    out = {k: np.full(len(values), np.nan) for k in ("days", "flybys", "turn")}
    for i, v in enumerate(values):
        q = dict(vinf=vinf, alt=alt, p0=p0, p1=p1)
        q[var] = float(v)
        out["turn"][i] = np.degrees(tours.max_turn(m, q["vinf"], q["alt"]))
        try:
            r = tours.pump_sequence(m, q["vinf"], q["p0"] * C.DAY, q["p1"] * C.DAY, alt_min=q["alt"], planet_radius=sysm.radius)
        except ValueError:                      # this v_inf does not reach the starting period
            continue
        if r["found"]:
            out["days"][i], out["flybys"][i] = r["total_time"] / C.DAY, r["flybys"]
    return dict(values=values, outputs=out)


def vary_rocket(c3, dry, dv, isp, diam, height, status, var, values, progress=print):
    """Launch mass, number of rockets that lift it and the margin of the largest, as one input changes."""
    from . import launch_vehicles as lv
    values = np.asarray(values, float)
    out = {k: np.full(len(values), np.nan) for k in ("mass", "count", "margin")}
    for i, v in enumerate(values):
        q = dict(c3=c3, dry=dry, dv=dv, isp=isp)
        q[var] = float(v)
        m = q["dry"] * np.exp(q["dv"] / (9.80665e-3 * q["isp"]))
        cap = [r["capacity_kg"] for r in lv.rank_vehicles(q["c3"], m, sc_diam_m=diam, sc_height_m=height, status=set(status))
               if np.isfinite(r["capacity_kg"]) and r["fits_fairing"]]
        out["mass"][i], out["count"][i] = m, sum(c >= m for c in cap)
        if cap:
            out["margin"][i] = 100.0 * (max(cap) / m - 1.0)
    return dict(values=values, outputs=out)


def dv_tof_tradeoff(spec: MGASpec, bodies: BodySet, *, n=8, penalty=10.0, progress=print, cancel=_noop):
    """Delta-v against total time of flight (epsilon constraint: Delta-v +
    penalty * excess over a TOF cap per 100 d, for n caps across the TOF
    bounds); non-dominated solutions, shortest first."""
    from .optimise import search_each
    bodies.require(spec.sequence, spec.launch[0] - 5, spec.launch[1] + sum(t[1] for t in spec.tof) + 5)
    prob = mga_problem(spec, bodies)
    lb, ub = prob.bounds()
    cost = mga_cost(prob, spec)
    prob.table()
    tmin, tmax = sum(t[0] for t in spec.tof), sum(t[1] for t in spec.tof)
    caps = np.linspace(tmin + 0.12 * (tmax - tmin), tmax, n)
    late = lambda X, k: cost(X) + penalty * np.maximum(0.0, prob.tof_total(X) - caps[k]) / 100.0                # noqa: E731
    X, _ = search_each(late, np.tile(lb, (n, 1)), np.tile(ub, (n, 1)), starts=max(2, 2 * spec.restarts), gens=max(200, spec.gens // 2),
                       hops=spec.hops // 2, seed=spec.seed, share=True, step=_each(progress, cancel, f"{n} flight times"))
    pts = [(float(prob.tof_total(x)[0]), float(prob.fitness(x[None])[0]), x) for x in X]
    pts.sort(key=lambda q: q[0])
    front, best_dv = [], np.inf
    for tof, dv, x in pts:
        if dv < best_dv - 0.005:                               # a longer flight has to save 5 m/s or more
            front.append(x)
            best_dv = dv
    return dict(spec=spec, solutions=[mga_solution(prob, x) for x in front], mode="tradeoff",
                all_points=np.array([(q[0], q[1]) for q in pts]))


# ------------------------------------------------- full-ephemeris multiple shooting
def _small_body_spk(key, sb, mjd0, mjd1, step_days=0.5):
    """The SPICE name of a small body for the SPICE-based refinement, on the
    same ephemeris as the design: its Horizons kernel, or an SPK written once
    from its two-body elements, cached under the elements' digest (a changed
    orbit solution with the same id gets its own file and takes precedence)."""
    from pathlib import Path
    from . import export
    from .jpl import CACHE_DIR
    sid = int(sb.spk_id or sb.spkid)
    if sb.use_spk and sb.kernel:
        spice.activate(sb.kernel, sid)
        return str(sid)
    dg = sb.source_info()["digest"][:12]
    path = Path(CACHE_DIR) / "spk" / f"{sid}_{dg}_{int(mjd0)}_{int(mjd1)}_2body.bsp"
    if not path.exists():
        et = spice.mjd2000_to_et(np.arange(mjd0, mjd1 + step_days, step_days))
        export.write_spk(path, sid, 10, "ECLIPJ2000", et, sb.state(et),
                         comment=f"two-body ephemeris of {sb.name} from SBDB elements (halo), digest {dg}")
    spice.activate(path, sid)
    return str(sid)


def _spice_problem(seq, bodies: BodySet, t0, tof, *, span, **kw):
    """MGAProblem on the SPICE ephemeris (small bodies through an SPK)."""
    from .mga import Body
    names, blist = [], []
    for k in seq:
        if k in bodies.small:
            sb = bodies.small[k]
            names.append(_small_body_spk(k, sb, span[0], span[1]))
            blist.append(Body(names[-1], 1e-9, 1.0, 1.0))
        else:
            names.append(k)
            blist.append(Body.planet(k))
    return MGAProblem(names, t0=tuple(t0), tof=[tuple(t) for t in tof], bodies=blist, slot=4, **kw), names


def _plain(d):
    """Floats and strings only (for display and pickling)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, (bool, str, type(None))):
            out[k] = v
        elif isinstance(v, (int, float, np.floating, np.integer)):
            out[k] = float(v)
    return out


def refine_transfer(spec: MGASpec, bodies: BodySet, x, *, mode="feasibility", per_leg=8, sample_return=None,
                    maxiter=60, flyby_altitude=None, flyby_beta_deg=None, entry_gamma_deg=-8.2,
                    progress=print, cancel=_noop):
    """Multiple shooting of the selected transfer in the Sun-centred DE440
    point-mass model (halo.refine.refine_mga): patch points along the
    patched-conic legs, flybys integrated through the planets' gravity, free
    epochs; 'feasibility' keeps the patched-conic impulses as the guess and
    restores continuity, 'min-dv' then minimises the impulses
    (halo.solvers.reduced_newton). sample_return = dict(x_return, t0, tof, vinf_dep_max) also
    refines the return leg (target -> Earth)."""
    from .propagate import propagate
    from .refine import Terminal, refine_mga
    from .mga import Body
    span = (spec.launch[0] - 30.0, spec.launch[1] + sum(t[1] for t in spec.tof) + 60.0)
    bodies.require(spec.sequence, span[0], span[1], "the refinement (with solver margins)")
    if sample_return:
        bodies.require([spec.target], sample_return["t0"][0] - 30.0,
                       sample_return["t0"][1] + sample_return["tof"][1] + 60.0, "the return-leg refinement")
    parts = []
    kw = dict(encoding=spec.encoding, vinf=(0.0, spec.vinf_max), vinf_free=spec.vinf_max,
              arrival=spec.arrival, rp_target=spec.rp_target, e_target=spec.e_target, flyby_model="periapsis",
              add_vinf_arr=spec.arrival != "flyby")
    # the patched-conic rendezvous / flyby ends at a planet's centre, which is singular when the planet is a
    # perturber: a planet rendezvous is refined as capture into a circular orbit at the minimum flyby altitude,
    # a planet flyby arrival with that planet left out of the perturbers
    tgt, note, perturbers = spec.target, "", None
    if tgt in PLANETS and spec.arrival == "rendezvous":
        B = Body.planet(tgt)
        kw.update(arrival="orbit", rp_target=B.safe_radius, e_target=0.0)
        note = (f"Rendezvous with {tgt.capitalize()} refined as capture into a circular orbit at "
                f"{B.safe_radius - B.radius:,.0f} km altitude; patched conics recomputed for the same capture.")
    terminal = None
    if tgt in PLANETS and spec.arrival == "flyby":
        B = Body.planet(tgt)
        rp = B.radius + (flyby_altitude if flyby_altitude is not None else B.safe_radius - B.radius)
        terminal = Terminal(kind="flyby", rp=rp, beta=None if flyby_beta_deg is None else np.radians(flyby_beta_deg))
        note = (f"Flyby arrival aimed at {rp - B.radius:,.0f} km altitude, B-plane angle "
                f"{'of the natural approach' if flyby_beta_deg is None else f'{flyby_beta_deg:.1f}°'}; "
                f"{tgt.capitalize()}'s gravity integrated.")
    elif tgt not in PLANETS and spec.arrival == "rendezvous":
        terminal = Terminal(kind="rendezvous")
    prob, _ = _spice_problem(spec.sequence, bodies, spec.launch, spec.tof, span=span, **kw)
    parts.append(("outbound" if sample_return else "transfer", prob, np.asarray(x, float), terminal))
    if sample_return:
        sr = sample_return
        span_r = (sr["t0"][0] - 30.0, sr["t0"][1] + sr["tof"][1] + 60.0)
        kw_r = dict(encoding="mga-1dsm", vinf=(0.0, sr["vinf_dep_max"]), add_vinf_dep=True, arrival="flyby",
                    flyby_model="periapsis", add_vinf_arr=False)
        prob_r, _ = _spice_problem([spec.target, "EARTH"], bodies, sr["t0"], [sr["tof"]], span=span_r, **kw_r)
        parts.append(("return", prob_r, np.asarray(sr["x_return"], float),
                      Terminal(kind="entry", gamma_deg=entry_gamma_deg)))
    out = []
    for name, prob, xx, term in parts:
        if cancel():
            raise Cancelled()
        pc = float(prob.fitness(xx[None])[0])
        progress(f"{name}: multiple shooting in DE440 ({'minimum Δv' if mode == 'min-dv' else 'feasibility'}), "
                 f"perturbers: Sun, planets of the sequence, Jupiter, Saturn")
        try:
            res, info = refine_mga(prob, xx, mode=mode, per_leg=per_leg, maxiter=maxiter,
                                   bodies=perturbers if name != "return" else None, terminal=term)
        except Exception as ex:  # noqa: BLE001  (reported in the app)
            out.append(dict(part=name, ok=False, error=str(ex), patched_conic_total=pc))
            progress(f"{name}: not refined: {ex}")
            continue
        eph = info["eph"]
        arcs, arc_t, arc_x, arc_et = [], [], [], []
        for i in range(len(res.states)):
            tt = np.linspace(res.epochs[i], res.epochs[i] + res.durations[i], 80)
            sol_ = propagate(eph, res.states[i], res.epochs[i], tt[-1], t_eval=tt, rtol=1e-12, atol=1e-13)
            X = eph.to_dim(sol_.x)
            arcs.append(X[:, :3])
            arc_x.append(X)
            arc_et.append(np.asarray(eph.et(sol_.t), float))
            arc_t.append(spice.et_to_mjd2000(arc_et[-1]))
        nodes_t = spice.et_to_mjd2000(eph.et(np.r_[res.epochs, res.epochs[-1] + res.durations[-1]]))
        dv = np.asarray(res.dv) * eph.vstar
        pcd = info["patched_conic"]
        out.append(dict(
            part=name, ok=bool(res.converged), iterations=int(res.iterations),
            residuals=[float(r) for r in res.residuals], initial_gap_km=float(info["initial_gap"]) * eph.lstar,
            n_patch=int(info["n_patch"]), perturbers=list(eph.bodies), mode=mode, nlp="reduced" if mode == "min-dv" else None,
            arcs=arcs, arc_t=arc_t, arc_x=arc_x, arc_et=arc_et, patch=np.array([a[0] for a in arcs]), node_t=nodes_t,
            impulses=[(float(nodes_t[i]), float(dv[i])) for i in range(len(dv)) if dv[i] > 1e-6],
            vinf_dep=float(info["vinf_dep"]), vinf_arr=float(info["vinf_arr"]), dsm_total=float(info["dsm_total"]),
            dv_arr=float(info["dv_arr"]), total=float(info["total"]), launch_excess=float(info.get("launch_excess", 0.0)),
            flyby_altitudes={k: float(v) for k, v in info["flyby_altitudes"].items()},
            patched_conic=dict(vinf_dep=float(pcd["vinf_out"][0]), vinf_arr=float(pcd["vinf_in"][-1]),
                               dsm_total=float(np.sum(pcd["dv_dsm"])) if prob.encoding == "mga-1dsm" else 0.0,
                               total=pc),
            kkt=res.info.get("kkt_certified"), message=str(res.info.get("nlp_message", "")),
            terminal=_plain(info["terminal"]), terminal_spec=None if term is None else
            dict(kind=term.kind, rp=term.rp, beta_deg=None if term.beta is None else float(np.degrees(term.beta)),
                 gamma_deg=term.gamma_deg, tol_rp_km=term.tol_rp_km, tol_beta_deg=term.tol_beta_deg,
                 tol_alt_km=term.tol_alt_km, tol_gamma_deg=term.tol_gamma_deg, tol_pos_km=term.tol_pos_km),
            continuity=dict(residual=float(res.residuals[-1]), reprop_position_km=info["repropagation"]["max_position_error_km"],
                            reprop_velocity_ms=info["repropagation"]["max_velocity_error_ms"]),
            optimizer=_plain(info["optimizer"]), accepted=bool(info["accepted"]),
            min_dv_rejected=(None if not res.info.get("min_dv_rejected") else
                             {k: v for k, v in res.info["min_dv_rejected"].items() if not isinstance(v, np.ndarray)}),
            note=note if name != "return" else "",
            force_model="DE440 point masses: Sun, " + ", ".join(eph.bodies),
            target_ephemeris=[dict(bodies.source_info(k), body=k) for k in dict.fromkeys(spec.sequence)],
            arrival=prob.arrival))
        progress(f"{name}: {'converged' if res.converged else 'not converged'} in {res.iterations} iterations, "
                 f"residual {res.residuals[-1]:.1e}; Δv {info['total']:.3f} km/s (patched conics {pc:.3f})")
    return dict(parts=out, sequence=list(spec.sequence))


def _into_ephemeris(m, x0, T, system, revs, mjd, patches_per_rev, progress=print):
    """One start date: the corrected path (halo.shooting.transition), and how it was reached; None when there is none."""
    from . import ephemeris_system as E
    from .shooting import HOMOTOPY, transition
    et0 = float(spice.mjd2000_to_et(mjd))
    days = revs * T * E.time_unit(m) / 86400.0
    eph = E.model(system, m, et0, days)
    last = None
    for steps in (None, HOMOTOPY):
        eph.eps = 1.0
        try:
            res = transition(m, x0, T, int(revs), et0, eph=eph, patches_per_rev=int(patches_per_rev), homotopy=steps)
        except (ArithmeticError, ValueError, RuntimeError):
            continue
        last = (res, "direct" if steps is None else "homotopy")
        if res.converged and eph.eps == 1.0:
            break
    return last


def _distance_from(curve, points):
    """Distance of each point from a curve that is straight between its samples."""
    from scipy.spatial import cKDTree
    i = cKDTree(curve).query(points)[1].clip(1, len(curve) - 2)              # the nearest sample, then the two pieces next to it
    d = np.full(len(points), np.inf)
    for a, b in ((curve[i - 1], curve[i]), (curve[i], curve[i + 1])):
        s = np.clip(np.sum((points - a) * (b - a), 1) / np.sum((b - a)**2, 1), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(points - a - s[:, None] * (b - a), axis=1))
    return d


def _ephemeris_path(m, res, system, base, samples=24):
    """The corrected arcs as one trajectory: in the rotating frame and relative to the larger primary, with the position defects between the arcs."""
    from . import ephemeris_system as E
    from .propagate import propagate
    eph = res.info["eph"]
    p1, p2 = m.primaries
    sols = [propagate(eph, x, t, t + d, t_eval=np.linspace(t, t + d, samples)) for x, t, d in zip(res.states, res.epochs, res.durations)]
    gap = max([float(np.linalg.norm(a.x[-1, :3] - b.x[0, :3])) for a, b in zip(sols[:-1], sols[1:])] or [0.0]) * m.lstar
    late = max([float(q) for q in np.abs(res.epochs[:-1] + res.durations[:-1] - res.epochs[1:])] or [0.0]) * eph.tstar
    X, t = np.vstack([s.x for s in sols]), np.concatenate([s.t for s in sols])
    syn, et = E.rotating(eph, X, t, p1, p2, m.mu), eph.et(t)
    dev = _distance_from(base[:, :3], syn) * m.lstar
    # altitudes in km, with the instantaneous distance of the primaries
    at = {p: (np.zeros((len(t), 3)) if p == eph.center else spice.state(p, et, eph.center, eph.frame)[:, :3]) for p in (p1, p2)}
    r = eph.to_dim(X)[:, :3]
    alt = [float(np.linalg.norm(r - at[p], axis=1).min() - C.RADIUS.get(p, 0.0)) for p in (p1, p2)]
    return dict(synodic=syn, t=spice.et_to_mjd2000(et), max_dev_km=float(dev.max()), altitude_km=alt, gap_km=gap, gap_s=late,
                about=p1, inertial=r - at[p1], companion=at[p2] - at[p1], frame=eph.frame,
                x0=np.asarray(eph.to_dim(res.states[0]), float), et0=float(et[0]), days=float(et[-1] - et[0]) / 86400.0,
                patches=dict(states=np.asarray(eph.to_dim(res.states), float), et=eph.et(res.epochs), days=res.durations * eph.tstar / 86400.0))


def ephemeris_orbit(po, system, *, revs=4, epoch_mjd=10000.0, patches_per_rev=8, progress=print, cancel=_noop):
    """Multiple shooting of a CR3BP periodic orbit in the ephemeris model
    (halo.shooting.transition): the orbit is stacked for `revs`
    revolutions, mapped to the inertial frame at the epoch and corrected
    with free states, durations and epochs; if the direct correction fails,
    the perturbers' masses are continued 0 -> 1. Returns the solution in the
    rotating frame for comparison with the CR3BP orbit."""
    from . import ephemeris_system as E
    if system not in E.SYSTEMS:
        raise ValueError(f"no ephemeris model for {system}")
    m = po.model
    et0 = float(spice.mjd2000_to_et(epoch_mjd))
    E.prepare(system, et0 - 2 * C.DAY, et0 + 1.1 * revs * po.period * E.time_unit(m) + 3 * C.DAY, progress)
    progress(f"{system}: {revs} revolutions, {revs * patches_per_rev} patch points, epoch {mjd2000_to_date(epoch_mjd)}")
    fine = po.states(20001).x                                # for the distance from it; every tenth point is drawn
    base = fine[::10]
    with E.planet_centres(system):
        got = _into_ephemeris(m, po.x0, po.period, system, revs, epoch_mjd, patches_per_rev, progress)
        if got is None:
            raise ValueError("the orbit could not be carried into the ephemeris model at this date")
        res, used = got
        path = _ephemeris_path(m, res, system, fine, 40)
    ok = bool(res.converged and res.info["eph"].eps == 1.0)
    progress(f"{'converged' if ok else 'not converged'} ({used}) in {res.iterations} iterations, "
             f"residual {res.residuals[-1]:.1e}; largest departure from the CR3BP orbit {path['max_dev_km']:,.0f} km")
    cfg = E.SYSTEMS[system]
    return dict(ok=ok, iterations=int(res.iterations), residuals=[float(r) for r in res.residuals],
                initial_gap=float(res.info["initial_gap"]), method=used, cr3bp=base, revs=revs, epoch=epoch_mjd, system=system,
                bodies=list(cfg["bodies"]), center=cfg["center"], model=m, x0_cr3bp=np.asarray(po.x0, float), period=float(po.period),
                patches_per_rev=int(patches_per_rev), samples=40, **path)


def small_body_elements(designation, label=None, progress=print):
    """Osculating elements of an asteroid or comet from the JPL Small-Body Database (asked once, then kept in the cache)."""
    from .smallbody import SmallBody
    b = SmallBody.from_sbdb(designation)
    progress(f"{b.name}: elements at JD {b.elements['epoch']:.1f}")
    return dict(name=label or b.name, elements=dict(b.elements), designation=designation)


def cycler_ephemeris_job(model, x0, period, system, *, revs=3, epoch_mjd=10000.0, dates=10, patches_per_rev=30,
                         progress=print, cancel=_noop):
    """A cycler or resonant orbit of the CR3BP carried into the DE440 ephemeris for `revs` periods, without manoeuvres.

    The result depends on where the Sun is at the start, so `dates` start dates are tried, spread over one synodic month
    (one period of the smaller body for other systems). For each one the orbit is corrected by multiple shooting with
    states, durations and epochs free, the arcs tied to each other in position, velocity and time; when that fails the
    masses of the other bodies are raised from 0 to 1. The one that stays closest to the CR3BP orbit is returned.
    It is a continuous path over these revolutions; it does not say that the motion is stable for longer."""
    from . import ephemeris_system as E
    from .propagate import propagate
    if system not in E.SYSTEMS:
        raise ValueError(f"no ephemeris model for {system}")
    cfg = E.SYSTEMS[system]
    m, x0, T = model, np.asarray(x0, float), float(period)
    month = 29.530589 if system == "earth-moon" else 2 * np.pi * m.tstar / 86400.0
    days = int(revs) * T * E.time_unit(m) / 86400.0
    first = float(spice.mjd2000_to_et(epoch_mjd))
    E.prepare(system, first - 0.03 * days * C.DAY - 2 * C.DAY, first + (month + 1.06 * days + 3) * C.DAY, progress)
    fine = propagate(m, x0, 0.0, T, t_eval=np.linspace(0.0, T, 20001)).x      # for the distance from it; every fifth point is drawn
    base = fine[::5]
    trials, best = [], None
    for k in range(int(dates)):
        if cancel():
            raise Cancelled()
        mjd = float(epoch_mjd) + month * k / int(dates)
        row = dict(epoch=mjd, date=mjd2000_to_date(mjd)[:10 if month > 15 else 16].replace("T", " "), ok=False)
        with E.planet_centres(system):
            got = _into_ephemeris(m, x0, T, system, revs, mjd, patches_per_rev, progress)
            if got is not None and got[0].converged and got[0].info["eph"].eps == 1.0:
                q = _ephemeris_path(m, got[0], system, fine)
                row.update(ok=q["gap_km"] < 1.0 and q["gap_s"] < 1.0 and min(q["altitude_km"]) > 0, gap_km=q["gap_km"], gap_s=q["gap_s"],
                           dev_km=q["max_dev_km"], altitude_km=q["altitude_km"])
                if row["ok"] and (best is None or q["max_dev_km"] < best["max_dev_km"]):
                    best = dict(q, epoch=mjd, method=got[1], iterations=int(got[0].iterations), samples=24)
        trials.append(row)
        progress(f"start {row['date']}: " + (f"continuous path, at most {row['dev_km']:,.0f} km from the CR3BP orbit" if row["ok"]
                                             else "no continuous path near the CR3BP orbit"))
    return dict(ok=best is not None, trials=trials, cr3bp=base, model=m, system=system, revs=int(revs), first=float(epoch_mjd),
                bodies=list(cfg["bodies"]), center=cfg["center"], patches_per_rev=int(patches_per_rev), period=T, x0_cr3bp=x0, **(best or {}))


# ------------------------------------------------- section workbench (linked views)
CONNECTION_TOL = dict(section_km=1e-3, position_km=1e-3, velocity_mms=1.0)


def branch_labels(po, t_probe=None):
    """Physical description of each (stable/unstable, sign) branch of po:
    the side of the orbit, relative to the secondary, that the arcs reach
    after a short propagation (forward for unstable, backward for stable)."""
    from . import cr3bp
    m = po.model
    X = po.states(200).x
    xc = float(np.mean(X[:, 0]))
    xs = 1 - m.mu
    other = f"{m.primaries[0].capitalize()} side" if xc < xs else "exterior side"
    t_probe = t_probe or 0.75 * po.period
    out = {}
    for stable in (False, True):
        for sign in (1, -1):
            W = cr3bp.manifold(po, stable=stable, branch=sign, n=24, t_max=t_probe)
            dx = np.median(W.result.xf[:, 0]) - xc
            side = f"{m.primaries[1].capitalize()} side" if dx * (xs - xc) > 0 else other
            verb = "arrives from the" if stable else "departs to the"
            out[(stable, sign)] = f"{verb} {side}"
    return out


SECTION_PRESETS = ["x = 1 − μ (through the secondary)", "y = 0 plane", "sphere about the secondary",
                   "periapsis about the secondary", "apoapsis about the secondary"]
SECTION_CHARTS = {0: ["(y, ẏ)", "(y, z)", "(ẏ, ż)", "(z, ż)"], 1: ["(x, ẋ)", "(x, z)", "(ẋ, ż)"],
                  2: ["(longitude, radial speed)", "(longitude, latitude)"], 3: ["(longitude, radius)", "(radius, speed)"],
                  4: ["(longitude, radius)", "(radius, speed)"]}


def orbit_at_jacobi(fam, Cj, progress=print, seed_index=None):
    """Family member corrected at the exact Jacobi constant (worker job)."""
    po = fam.at_jacobi(Cj, seed_index=seed_index)
    if abs(po.jacobi-Cj)>1e-9:
        raise ValueError("Correction missed the requested Jacobi constant.")
    if seed_index is not None:
        def distance(i):
            return np.linalg.norm(np.r_[fam[i].x0-po.x0, (fam[i].period-po.period)/po.period])
        if any(distance(i)+1e-9 < distance(seed_index)*.5 for i in fam.jacobi_candidates(Cj)):
            raise ValueError("Correction converged closer to another branch. Refine the family first.")
    return po


def match_families(families, Cj, seeds, progress=print):
    """Correct a particular pair at fixed C. The same primary names alone do not determine units."""
    a,b = families
    if (a.model.mu,a.model.lstar,a.model.tstar,a.model.primaries)!=(b.model.mu,b.model.lstar,b.model.tstar,b.model.primaries):
        raise ValueError("Choose two families with identical masses and units.")
    pair=[]
    for fam,seed in zip(families,seeds):
        if not fam.jacobi.min()-1e-12 <= Cj <= fam.jacobi.max()+1e-12:
            raise ValueError("Target C is outside the sampled overlap.")
        progress(f"Correcting {fam.name} at C = {Cj:.12f}")
        pair.append(orbit_at_jacobi(fam,Cj,seed_index=seed))
    return pair


def matched_sections(pair,system,realm="secondary",max_crossings=2,n=160,progress=print):
    from . import manifold_links as ML
    a,b=pair
    progress("Tracing matched manifolds to the section")
    res=ML.connect(a,b,realm=realm,max_crossings=max_crossings,n=n)
    return dict(res=res,po_a=a,po_b=b,scan=None,names=(a.family,b.family),system=system)


# ------------------------------------------------- target ephemeris: screening vs Horizons
def _entry_for(sb):
    return next((e for e in neo_catalog() if str(e["spkid"]) == str(sb.spkid)), None)


def horizons_target(target: Target, mjd0, mjd1, progress=print, cancel=_noop) -> Target:
    """The same target on a Horizons ephemeris covering [mjd0, mjd1]: the
    bundled kernel for catalogue objects, otherwise a Horizons SPK (or state
    vectors written to an SPK) fetched once and cached; needs the network
    for objects outside the catalogue."""
    import copy
    sb = target.small
    if sb is None:
        return target
    e = _entry_for(sb)
    if e is not None and e.get("ephemeris"):
        t = catalog_target(e)
        t.key = target.key
        return t
    sb2 = copy.copy(sb)
    progress(f"{sb.name}: fetching a Horizons ephemeris {mjd2000_to_date(mjd0)} to {mjd2000_to_date(mjd1)}")
    sb2.load_spk(mjd2000_to_date(mjd0), mjd2000_to_date(mjd1))
    return Target(target.key, target.name, sb2)


def screening_target(target: Target) -> Target:
    """The same target on its SBDB osculating elements (two-body)."""
    import copy
    sb = target.small
    if sb is None or not sb.use_spk:
        return target
    sb2 = copy.copy(sb)
    sb2.use_spk, sb2.kernel, sb2.ephemeris = False, None, {}
    return Target(target.key, target.name, sb2)


def compare_target_sources(spec: MGASpec, bodies: BodySet, x, *, progress=print, cancel=_noop):
    """The same candidate evaluated on the screening elements and on the
    Horizons ephemeris of every small body in the sequence: target position at
    each encounter, arrival speed and Delta-v; then a local re-optimisation on
    the Horizons ephemeris. Used before a refinement so that the spacecraft
    problem and the target ephemeris are not confused."""
    from .optimise import polish
    small = [k for k in dict.fromkeys(spec.sequence) if k in bodies.small]
    if not small:
        return dict(ok=False, reason="no small body in the sequence: planets come from DE440 in both cases")
    lo, hi = spec.launch[0] - 5, spec.launch[1] + sum(t[1] for t in spec.tof) + 5
    scr, hor, notes = BodySet(), BodySet(), []
    for k in small:
        t = Target(k, k, bodies.small[k])
        scr.add(screening_target(t))
        try:
            hor.add(horizons_target(t, lo, hi, progress=progress))
        except Exception as ex:  # noqa: BLE001  (offline: keep the screening result and say so)
            return dict(ok=False, reason=f"Horizons ephemeris not available for {bodies.small[k].name} ({ex}); "
                                         "the screening result is retained and identified as such")
    for k in small:
        hor.require([k], lo, hi, "the comparison")
    ps, ph = mga_problem(spec, scr), mga_problem(spec, hor)
    ss, sh = mga_solution(ps, x), mga_solution(ph, x)
    rows = []
    for n_s, n_h in zip(ss["nodes"], sh["nodes"]):
        if n_s["body"] in small:
            et = float(spice.mjd2000_to_et(n_h["mjd"]))
            d = np.linalg.norm(scr.state(n_s["body"], et)[0, :3] - hor.state(n_s["body"], et)[0, :3])
            rows.append(dict(body=n_s["body"], kind=n_s["kind"], date=n_h["date"], target_offset_km=float(d),
                             vinf_screening=float(n_s["vinf_in"] if n_s["kind"] != "launch" else n_s["vinf_out"]),
                             vinf_horizons=float(n_h["vinf_in"] if n_h["kind"] != "launch" else n_h["vinf_out"])))
    lb, ub = ph.bounds()
    progress("local re-optimisation on the Horizons ephemeris")
    p = polish(ph.fitness, np.asarray(x, float), lb, ub)
    xp = p.x if p.f < sh["dv_total"] else np.asarray(x, float)
    sp_ = mga_solution(ph, xp)
    return dict(ok=True, rows=rows, dv_screening=ss["dv_total"], dv_horizons_same_x=sh["dv_total"],
                dv_horizons_polished=sp_["dv_total"], solution=sp_, solution_same_x=sh,
                screening=[scr.source_info(k) for k in small], horizons=[hor.source_info(k) for k in small],
                bodies_horizons=hor)


# ------------------------------------------------------------- family browser
def orbit_diagnostics(po):
    """Inspector values of a periodic orbit: period, amplitudes, Floquet
    multipliers, stability indices and one-period closure (km, mm/s)."""
    from .propagate import propagate
    m = po.model
    X = po.states(400).x
    lam = np.linalg.eigvals(po.monodromy)
    xf = propagate(m, po.x0, 0.0, po.period, rtol=1e-13, atol=1e-13).xf
    amp = 0.5 * np.ptp(X[:, :3], axis=0)
    nus = np.atleast_1d(po.stability_indices())
    return dict(C=float(po.jacobi), period_tu=float(po.period), period_days=float(po.period * m.tstar / 86400),
                amplitude_lu=amp, amplitude_km=amp * m.lstar, multipliers=lam,
                stability_indices=[complex(v) for v in nus[:2]], stability=float(po.stability),
                closure_km=float(np.linalg.norm(xf[:3] - po.x0[:3]) * m.lstar),
                closure_mms=float(np.linalg.norm(xf[3:] - po.x0[3:]) * m.vstar * 1e6),
                unstable=bool(np.max(np.abs(lam)) > 1 + 1e-6))


def catalogue_comparison(po, system="earth-moon"):
    """The member of the JPL periodic-orbit catalogue nearest to this orbit
    (bundled Earth-Moon subset: L1 halo N, L2 halo S, L1 Lyapunov, DRO)
    against the orbit of this family that corresponds to it.

    The catalogue may start an orbit at the other of its two perpendicular
    crossings, so both are tried. This family's orbit is corrected at the
    Jacobi constant of the member or, where the family turns back in it, at its
    z0 or x0. None when no member is near enough to correct to."""
    import json
    from pathlib import Path
    from . import cr3bp
    if system != "earth-moon":
        return None
    cat = json.loads((Path(__file__).resolve().parent / "data" / "jpl_periodic_subset.json").read_text(encoding="utf-8"))
    fam = (po.family or "").lower()
    key = ("halo-1-N" if "l1 halo n" in fam else "halo-2-S" if "l2 halo s" in fam else
           "lyapunov-1-None" if "l1" in fam and "lyap" in fam else "dro-None-None" if "dro" in fam else None)
    if key is None:
        return None
    rows = np.array([[float(v) for v in r] for r in cat[key]["data"]])

    def away(x, T):
        return np.linalg.norm(rows[:, :6] - x, axis=1) + np.abs(rows[:, 7] - T)
    crossings = [po.x0, cr3bp.propagate(po.model, po.x0, 0.0, po.period / 2).xf]
    x = min(crossings, key=lambda q: away(q, po.period).min())
    k = int(np.argmin(away(x, po.period)))
    x0, Cc, T, stab = rows[k, :6], rows[k, 6], rows[k, 7], rows[k, 8]
    start, mine = away(x, po.period)[k], None
    for _ in range(3):                                      # again from the result: near a turning point two orbits share C
        q = x if mine is None else mine.x0
        guesses = [(q, dict(fix="jacobi", jacobi=Cc))]
        for comp, name in ((2, "z"), (0, "x")) if abs(x0[2]) > 1e-9 else ((0, "x"),):
            moved = q.copy()
            moved[comp] = x0[comp]
            guesses.append((moved, dict(fix=name)))
        found = [] if mine is None else [mine]
        for guess, opts in guesses:
            try:
                found.append(cr3bp.correct_symmetric(po.model, guess, (po if mine is None else mine).period / 2, sym=po.symmetry, **opts))
            except RuntimeError:
                continue
        if not found:
            return None
        mine = min(found, key=lambda o: away(o.x0, o.period)[k])
        if away(mine.x0, mine.period)[k] < 1e-9:
            break
    if away(mine.x0, mine.period)[k] > 0.1 * start + 1e-6:     # it went to another orbit
        return None
    return dict(key=key, C=float(Cc), dx0=float(np.linalg.norm(mine.x0 - x0)), dT=float(abs(mine.period - T)),
                stability_catalogue=float(stab), stability=float(mine.stability), period=float(T))


# ------------------------------------- advanced tools (improvement plan, last section)
from . import constants as CONST  # noqa: E402  (the jobs below take a Jacobi constant named C)


# -------------------------------------------- cyclers and families in any CR3BP
def system_scales(system):
    """Numbers the pages use to set limits that suit a system."""
    from . import discovery as D
    m = cr3bp_model(system)
    d = D.system_data(m)
    return dict(model=m, mu=m.mu, period_days=2 * np.pi * m.tstar / C.DAY, lu_km=m.lstar, hill_km=d.hill * m.lstar, C_L=d.C_L,
                r1_km=d.r1 * m.lstar, r2_km=d.r2 * m.lstar, names=tuple(p.title() for p in m.primaries),
                half_days=D.default_half_period(d) * m.tstar / C.DAY)


def cyclers_job(system="earth-moon", kind="resonant", resonances=((3, 1), (2, 1), (3, 2), (1, 2)), kmax=(3, 3), n_C=6,
                exact_klass=None, C_values=None,
                alt2_min_km=0.0, alt2_max_km=None, alt1_min_km=0.0, T_max_days=None, max_nu=None, prograde=True,
                sort="stability", limit=40, every=100, progress=print, cancel=_noop):
    """Cyclers of any CR3BP system.

    kind: "resonant" (p:q, computed here), "k1k2" (through the L1 neck, classes
    up to kmax or exact ``exact_klass``, at n_C energies) or "jpl" (resonant
    families of the JPL catalogue, Earth-Moon only). The altitude, period and
    stability limits filter the result; `found` counts what was computed before them."""
    from . import cyclers as _cy
    from . import discovery as D
    m = cr3bp_model(system)
    sysd = D.system_data(m)
    reach = 3.0 if alt2_max_km is None else max((float(alt2_max_km) + sysd.r2 * m.lstar) / (sysd.hill * m.lstar), 0.5)
    found = []
    if kind == "k1k2":
        t_cap = None if T_max_days is None else max(
            min(0.5 * float(T_max_days) * C.DAY / m.tstar, 1.4 * D.default_half_period(sysd)),
            D.default_half_period(sysd),
        )
        found = D.find_cyclers(m, C=C_values, n_C=int(n_C),
                               klass=tuple(exact_klass) if exact_klass is not None else None,
                               kmax=tuple(kmax), n=2400, prograde=prograde,
                               t_max=t_cap, progress=progress, cancel=cancel)
    elif kind == "jpl":
        if system != "earth-moon":
            raise ValueError("the JPL catalogue's resonant families are used for the Earth-Moon system only")
        for p, q in resonances:
            progress(f"JPL catalogue {p}:{q}")
            try:
                fam = _cy.cycler_family(m, p, q, every=int(every))
            except Exception as exc:  # noqa: BLE001
                progress(f"  skipped {p}:{q}: {exc}")
                continue
            for po in fam.orbits:
                o = D.measure(sysd, po.x0[0], po.x0[4], 0.5 * po.period)
                if o.defect < 1e-6 and not o.impact:
                    o.tag.update(p=p, q=q)
                    found.append(o)
    else:
        for p, q in resonances:
            found += D.find_resonant(m, int(p), int(q), reach=min(reach, 4.0), progress=progress, cancel=cancel)
    hits = [o for o in found
            if o.altitude2_km >= alt2_min_km and (alt2_max_km is None or o.altitude2_km <= alt2_max_km)
            and o.altitude1_km >= alt1_min_km and (T_max_days is None or o.period_days <= T_max_days)
            and (max_nu is None or max(abs(o.nu), abs(o.nu_z)) <= max_nu)]
    key = {"stability": lambda o: max(abs(o.nu), abs(o.nu_z)), "closest": lambda o: o.d2, "period": lambda o: o.half,
           "energy": lambda o: -o.C}[sort]
    hits.sort(key=key)
    progress(f"{len(found)} cyclers computed, {len(hits)} within the limits"
             + (f", best {limit} kept" if len(hits) > limit else ""))
    return dict(system=system, model=m, kind=kind, hits=hits[: int(limit)], found=len(found), matched=len(hits))


def ross_benchmarks_job(classes=None, progress=print):
    """Load representative planar-stable Earth–Moon
    (k1, k2)-cyclers instantaneously for interactive exploration and animation."""
    from . import discovery as D
    cls_list = list(classes) if classes else [(3, 1), (3, 3), (3, 2), (2, 1), (1, 1)]
    hits = []
    for kl in cls_list:
        progress(f"AAS 25-621: measuring an Earth–Moon ({kl[0]},{kl[1]}) cycler")
        hits.append(D.ross_benchmark(tuple(kl)))
    return dict(system="earth-moon", model=hits[0].model, kind="k1k2", hits=hits, found=len(hits), matched=len(hits))


def orbit_passes(model, T, X):
    """Closest approaches to both bodies in one sampled period (parabolic
    refinement): lists of dict(days, altitude_km, speed_kms) per body."""
    out = []
    for x, p in ((-model.mu, model.primaries[0]), (1 - model.mu, model.primaries[1])):
        rel = X[:, :3] - [x, 0, 0]
        d = np.linalg.norm(rel, axis=1)
        P = T[-1] - T[0]                                  # the path closes: its first sample is the last
        q, tq = np.r_[d[-2], d, d[1]], np.r_[T[-2] - P, T, T[1] + P]
        rows = []
        for i in range(len(d) - 1):
            a, b, c_ = q[i], q[i + 1], q[i + 2]
            if b <= a and b < c_:
                h1, h2 = tq[i] - tq[i + 1], tq[i + 2] - tq[i + 1]
                # parabola through three unequally spaced samples of d^2 (close to quadratic at a pass)
                A = np.linalg.solve([[h1 * h1, h1], [h2 * h2, h2]], [a * a - b * b, c_ * c_ - b * b])
                u = -A[1] / (2 * A[0]) if A[0] > 0 else 0.0
                r = np.sqrt(max(b * b + A[0] * u * u + A[1] * u, 0.0))
                when = (T[i] + u) % P
                rows.append(dict(days=float((when if when < 0.999999 * P else 0.0) * model.tstar / C.DAY),
                                 altitude_km=float(r * model.lstar - C.RADIUS.get(p, 0.0)),
                                 speed_kms=float(np.linalg.norm(X[i, 3:6]) * model.vstar), xy=X[i, :2].tolist()))
        out.append(sorted(rows, key=lambda r: r["days"]))
    return out


def _member(o, n=240):
    """Family member of a planar SymOrbit for the views."""
    T, X = o.path(n)
    nu = max(o.nu, o.nu_z, key=abs)
    return dict(T=T, X=X, C=o.C, T_days=o.period_days, nu=float(nu), alt1=o.altitude1_km, alt2=o.altitude2_km, x0=o.state,
                period=o.period, sym=o, text=_member_text(o.model, o.C, o.period_days, o.nu, o.nu_z, o.altitude1_km, o.altitude2_km))


def _member_po(po, n=240):
    """The same for a spatial PeriodicOrbit."""
    s = po.states(n)
    m = po.model
    d = [np.linalg.norm(s.x[:, :3] - [x, 0, 0], axis=1).min() * m.lstar - C.RADIUS.get(p, 0.0)
         for x, p in ((-m.mu, m.primaries[0]), (1 - m.mu, m.primaries[1]))]
    nu = np.real(np.atleast_1d(po.stability_indices()))
    a, b = (nu[0], nu[1]) if len(nu) > 1 else (po.stability, np.nan)
    T = po.period * m.tstar / C.DAY
    return dict(T=s.t, X=s.x, C=po.jacobi, T_days=T, nu=float(a), alt1=d[0], alt2=d[1], x0=po.x0, period=po.period, sym=None,
                po=po, text=_member_text(m, po.jacobi, T, a, b, *d))


def _member_text(m, Cj, T, a, b, d1, d2):
    p1, p2 = (p.title() for p in m.primaries)
    return (f"C = {Cj:.7f}\nperiod {T:,.3f} d\nstability ν {a:,.4g} and {b:,.4g}\n"
            f"lowest over {p1} {d1:,.0f} km\nlowest over {p2} {d2:,.0f} km")


def orbit_family_job(orbit=None, po=None, n=70, progress=print, cancel=_noop):
    """The family of one orbit, continued in both directions: a planar
    symmetric orbit (discovery.SymOrbit, or a PeriodicOrbit of that shape) by
    discovery.follow, a spatial symmetric one by the CR3BP continuation.
    members are ordered along the family; `seed` is the starting orbit."""
    from . import cr3bp
    from . import discovery as D
    if orbit is None and po is not None and np.abs(po.x0[[1, 2, 3, 5]]).max() < 1e-9:
        orbit = D.measure(D.system_data(po.model), po.x0[0], po.x0[4], 0.5 * po.period)
        if orbit.defect > 1e-5:
            raise ValueError("this orbit is not symmetric about the x-axis: its family cannot be continued here")
    if orbit is not None:
        progress(f"continuing {orbit.kind} from C = {orbit.C:.6f}")
        f = D.follow(orbit, n=int(n), progress=progress, cancel=cancel)
        mem = [_member(o) for o in f.members]
        win = [dict(member=_member(w["mid"], 500), C=(min(w["lo"].C, w["hi"].C), max(w["lo"].C, w["hi"].C)), dC=w["dC"],
                    width_km=w["width_km"]) for w in f.windows]
        progress(f"{len(mem)} members, {len(win)} windows stable in the plane")
        return dict(model=orbit.model, kind=orbit.kind, members=mem, seed=f.seed, ends=f.ends, windows=win,
                    marks=[dict(name=nm_, C=o.C, T_days=o.period_days) for nm_, o, _ in f.marks], family=f, planar=True)
    m, x0 = po.model, po.x0
    if abs(x0[2]) < 1e-9 and abs(x0[5]) > 1e-9 and np.abs(x0[[1, 3]]).max() < 1e-9:
        sym = "x-axis"
    elif np.abs(x0[[1, 3, 5]]).max() < 1e-9:
        sym = "xz"
    else:
        raise ValueError("this orbit does not start on a symmetry axis: its family cannot be continued here")
    progress(f"continuing the {sym} symmetric family from C = {po.jacobi:.6f}")
    seed = cr3bp.correct_symmetric(m, x0, 0.5 * po.period, sym=sym, fix="z" if sym == "xz" else "vz", tol=1e-10)
    free = list(cr3bp._SYM[sym]["free"])
    a = cr3bp.continue_family(m, seed, n=int(n), sym=sym)
    v = lambda o: np.append(o.x0[free], 0.5 * o.period)  # noqa: E731
    b = cr3bp.continue_family(m, seed, n=int(n), sym=sym, direction=v(a[0]) - v(a[1])) if len(a) > 1 else a
    orbs = list(b.orbits[1:])[::-1] + list(a.orbits)
    mem = [_member_po(o) for o in orbs]
    progress(f"{len(mem)} members")
    return dict(model=m, kind=po.family or "spatial family", members=mem, seed=len(b.orbits) - 1, ends=("", ""), windows=[],
                marks=[dict(name=k, C=o.jacobi, T_days=o.period * m.tstar / C.DAY)
                       for q in (a, b) for _, k, _, o in q.bifurcations if o is not None], family=None, planar=False)


def vertical_branches_job(family=None, n=50, progress=print, cancel=_noop):
    """The three-dimensional families that leave a planar one at its
    vertical-critical orbits (nu_z = +1), each in the form of orbit_family_job."""
    from . import discovery as D
    out = []
    for f in D.vertical_branches(family, n=int(n), progress=progress):
        out.append(dict(model=f.model, kind=f.name, members=[_member_po(o) for o in f.orbits], seed=0, ends=("", ""),
                        windows=[], marks=[], family=None, planar=False))
    progress(f"{len(out)} three-dimensional branches")
    return out


def manifold_flow(tubes, n=160):
    """Manifold arcs as clouds in time order: the unstable arcs leave the
    orbit, the stable ones (integrated backwards) are played towards it."""
    out = []
    for t in tubes:
        if t["arcs"]:
            P = np.array([a[::-1, :3] if t["stable"] else a[:, :3] for a in t["arcs"]])
            out.append(dict(P=P, stable=t["stable"], branch=t["branch"]))
    return out


def colored_flow(tubes):
    """manifold_flow with a colour and a name for each branch."""
    out = manifold_flow(tubes)
    for a in out:
        a["color"] = ((80, 220, 120) if a["branch"] > 0 else (40, 160, 90)) if a["stable"] else ((255, 90, 70) if a["branch"] > 0 else (255, 160, 60))
        a["name"] = f"{'stable' if a['stable'] else 'unstable'} branch {a['branch']:+d}"
    return out


# ================================================================ orbit basics (one body)
def _orbit_inputs(body, el, et0, zonal=True):
    from . import orbit as O
    b = O.Body.get(body, et0, zonal=zonal)
    return b, O.Elements(**el)


def orbit_numerical(body, el, et0, days, zonal=True, progress=None):
    """Osculating Ω, ω, a, e, i from the ephemeris model (J2 + Sun + Moon/Earth)
    next to the secular J2 mean elements."""
    from . import orbit as O
    b, e = _orbit_inputs(body, el, et0, zonal)
    n = int(min(4000, max(400, days * 86400.0 / (2 * np.pi * np.sqrt(e.a**3 / b.mu)) * 40)))
    t, X = O.propagate_numerical(e, b, et0, days, n_out=n)
    H = O.elements_history(X, b.mu)
    return dict(t=t, a=H[:, 0], e=H[:, 1], i=H[:, 2], raan=np.unwrap(H[:, 3]), argp=np.unwrap(H[:, 4]), days=days)


def orbit_eclipses(body, el, et0, days, zonal=True, progress=None):
    from . import orbit as O
    b, e = _orbit_inputs(body, el, et0, zonal)
    ecl = O.eclipses(e, b, et0, days)
    period = 2 * np.pi * np.sqrt(e.a**3 / b.mu)
    rows = [dict(body=x.body, start=x.start, end=x.end, umbra_start=x.umbra_start, umbra_end=x.umbra_end,
                 depth=x.depth, duration=x.duration, umbra=x.umbra_duration) for x in ecl]
    return dict(rows=rows, summary=O.eclipse_summary(ecl, days, period), et0=et0, days=days)


def moon_cycles(et0, et1, progress=None):
    """Mean and osculating lunar node and perigee, the Sun's angle from the
    node, and the eclipses between et0 and et1."""
    from . import orbit as O
    n = int(min(8000, max(400, (et1 - et0) / 86400.0)))
    ets = np.linspace(et0, et1, n)
    osc = O.moon_osculating(ets)
    s = np.atleast_2d(spice.position("SUN", ets, "EARTH", "ECLIPJ2000"))
    sun_lon = np.degrees(np.arctan2(s[:, 1], s[:, 0])) % 360
    if progress:
        progress("moon cycles: searching for eclipses")
    ev = O.find_eclipses(et0, et1)
    return dict(et=ets, node_mean=O.moon_mean_node(ets), perigee_mean=O.moon_mean_perigee(ets),
                node_osc=osc["node"], perigee_osc=osc["perigee"], sun_minus_node=(sun_lon - osc["node"]) % 360,
                events=[dict(kind=x.kind, type=x.type, et=x.et, gamma=x.gamma, node_angle=x.node_angle,
                             tdb=x.tdb, utc=x.utc) for x in ev],
                periods=O.lunar_periods())


def orbit_sweep(body, el, et0, span_days, var, lo, hi, n, outputs, zonal=True, var2=None, lo2=0.0, hi2=1.0, n2=11,
                progress=None):
    from . import orbit as O
    b = O.Body.get(body, et0, zonal=zonal)
    e = O.Elements(**el)
    values = np.linspace(lo, hi, int(n))
    if var2:
        values2 = np.linspace(lo2, hi2, int(n2))
        Z = O.sweep2(e, b, et0, span_days, var, values, var2, values2, outputs[0], progress=progress)
        return dict(values=values, var=var, values2=values2, var2=var2, output=outputs[0], grid=Z)
    res = O.sweep(e, b, et0, span_days, var, values, outputs, progress=progress)
    return dict(values=values, var=var, outputs=res)


# ------------------------------------------------- reaching an orbit
def orbit_transfer_job(system="earth-moon", target="NRHO in 9:2 resonance (south)", size_km=None, x0=None, period=None, route="direct",
                       h_km=185.0, t_max_days=20.0, h_flyby_km=100.0, inclination=None, progress=print, cancel=_noop):
    """Transfers from a parking orbit to a periodic orbit (halo.orbit_transfer.search)."""
    from . import orbit_transfer as OT
    r = OT.search(system, target, size_km, x0=x0, period=period, route=route, h_km=h_km, t_max_days=t_max_days, h_flyby_km=h_flyby_km,
                  inclination=inclination, progress=progress, cancel=cancel)
    if r["transfers"] is None:
        raise Cancelled
    return r


def torus_job(po=None, amplitude_km=1000.0, mode="max", revolutions=40, method="gmos", phase=(0.0, 0.0), progress=print):
    """The quasi-periodic orbits about a periodic orbit, for the page Periodic orbits. phase: the angles [deg] of the first point, for the method "phased"."""
    from . import tori
    m = po.model
    lam = po.eig()[0]
    alpha, w = tori.center_mode(po, mode)
    progress(f"looking for the torus of {amplitude_km:,.0f} km about the orbit")
    t0, grid, info = _time.perf_counter(), None, None
    if method == "surface":
        grid, history = tori.surface_about(po, amplitude_km / m.lstar, mode=mode, partial=True)
        circle, U = grid.circles(8)
        unknowns = grid.U.size + 2
    elif method == "phased":
        circle, U, history, info = tori.phased_about(po, amplitude_km / m.lstar, theta=tuple(np.radians(phase)), mode=mode, partial=True)
        unknowns = circle.U.size + 2
    else:
        circle, U, history = tori.torus_about(po, amplitude_km / m.lstar, mode=mode, partial=True)
        unknowns = circle.U.size + 2
    seconds = _time.perf_counter() - t0
    picture = tori.torus_picture(circle, U, revolutions, per_piece=21, full=True)
    base = info["base"] if info else circle                                    # the curve at the angles (0, 0), where the size is measured
    away = [tori.hyperbolic_bundle(circle, stable) for stable in (True, False)] if po.stability > 1.5 else None
    theta = info["theta"] if info else (0.0, 0.0)
    if info:
        info["reference_at"] = tori.at_phase(info["reference"], info["reference_curves"], *theta)[0]
    centre, stm = po.x0, np.eye(6)
    if theta[0]:
        from .propagate import propagate
        s = propagate(m, po.x0, 0.0, theta[0] / (2 * np.pi) * po.period, stm=True)
        centre, stm = s.xf, s.stm
    e = np.exp(1j * 2 * np.pi * np.arange(96) / 96)                            # the ellipse of the linear motion at the same angle along the orbit
    lin = centre + base.amplitude * np.real(np.outer(e, stm @ w)) / np.linalg.norm(np.real(np.outer(e, w))[:, :3], axis=1).max()
    return dict(orbit=po, circle=circle, circles=U, history=history, surface=picture["mesh6"][..., :3], path=picture["track6"][..., :3], **picture, multipliers=lam, alpha=alpha,
                vector=w / np.linalg.norm(w[:3]), asked_km=amplitude_km, size_km=base.amplitude * m.lstar, between=tori._off_grid(U, circle), growth=po.stability,
                linear=lin, centre=centre, mode=mode, method=method, seconds=seconds, unknowns=unknowns, grid=None if grid is None else grid.U,
                found_km=float(np.sqrt(tori.mean_square(base.U)) / tori.linear_spread(po, mode)) * m.lstar, theta=theta, base=base, info=info, away=away)


def station_keeping_job(po=None, burns_per_rev=None, look_ahead=None, position_km=1.0, velocity_cms=1.0, burn_percent=1.0, smallest_cms=0.0,
                        days=None, trials=100, sweep=True, progress=print, cancel=_noop):
    """Cost of staying on a periodic orbit (halo.station_keeping), with the cost for other look-ahead times when `sweep`."""
    from . import station_keeping as SK
    kw = dict(burns_per_rev=burns_per_rev, position_km=position_km, velocity_cms=velocity_cms, burn_percent=burn_percent, smallest_cms=smallest_cms)
    looks = [h for h in SK.LOOK_AHEAD if h <= max(3.0, SK.suggested_look_ahead(po))]
    r = SK.simulate(po, look_ahead=look_ahead, days=days, trials=trials, progress=lambda i, n: progress(f"burn {i}/{n}"), cancel=cancel, **kw)
    if sweep and not cancel():
        r["sweep"] = SK.compare(po, looks, days=days, trials=max(20, trials // 4), progress=lambda i, n: progress(f"look-ahead time {i}/{n}"), cancel=cancel, **kw)
    if cancel():
        raise Cancelled
    return r


def own_trajectory_job(own=None, progress=print, cancel=_noop):
    """A trajectory from a file (halo.own_trajectory.Own) against Halo's models: from point to point, then the whole flight."""
    from . import own_trajectory as OWN
    progress("from each point to the next")
    r = OWN.intervals(own)
    if cancel():
        raise Cancelled
    progress("the whole flight")
    flights = OWN.compare(own, burns=r["burns"])
    if cancel():
        raise Cancelled
    return dict(own=own, intervals=r, flights=flights)


def refine_trajectory_job(own=None, key="elliptic", burns=None, follows=None, progress=print, cancel=_noop):
    """The trajectory of another model that is nearest to the one of a file (halo.model_change.refine)."""
    from . import model_change
    r = model_change.refine(own, key, burns=burns, follows=follows, progress=lambda n, gap: progress(f"step {n}"), cancel=cancel)
    if cancel():
        raise Cancelled
    return r


# ------------------------------------------------- manifolds & connections
def connections_search(system="earth-moon", orbit_a="L1 Lyapunov", orbit_b="L2 Lyapunov", size=0.15, size_b=None,
                       realm="secondary", scan=False, n=160, max_crossings=2, progress=print):
    """Heteroclinic / homoclinic connections in one system (halo.manifold_links.search)."""
    from . import manifold_links as ML
    return ML.search(system, orbit_a, orbit_b, size, size_b, realm, scan, n, max_crossings, progress=progress)


def connections_two_systems(system_a="earth-moon", system_b="sun-earth", orbit_a="L2 Lyapunov", orbit_b="L2 Lyapunov",
                            size=0.15, size_b=None, n=48, revolutions=1.6, progress=print):
    """Patched connection between two systems that share a body (halo.manifold_links.search_systems)."""
    from . import manifold_links as ML
    return ML.search_systems(system_a, system_b, orbit_a, orbit_b, size, size_b, n, revolutions, progress=progress)


def connections_klmr_benchmark(max_crossings=2, n=160, progress=print):
    """Exact Koon–Lo–Marsden–Ross (2000) Fig. 22(b) / (2022) Fig. 3.5.1(b) Sun–Jupiter benchmark.

    Uses KLMR's μ = 9.537e-4 and C_KLMR = 3.037, converted to Halo's Jacobi convention:
    ``C_Halo = C_KLMR - μ(1 - μ)``.
    """
    from pathlib import Path
    import json
    from . import manifold_links as ML
    from .models import CR3BP

    mu_klmr = 9.537e-4
    c_klmr = 3.037
    m_ref = CR3BP.system("sun-jupiter")
    m = CR3BP(mu=mu_klmr, lstar=m_ref.lstar, tstar=m_ref.tstar, primaries=m_ref.primaries)
    c_halo = m.klmr_to_halo_jacobi(c_klmr)
    po_a = ML.lyapunov(m, "L1", C=c_halo)
    po_b = ML.lyapunov(m, "L2", C=c_halo)
    res = ML.connect(po_a, po_b, realm="secondary", n=int(n), max_crossings=int(max_crossings))
    # Load digitized KLMR reference points if present
    digitized = None
    for cand in (
        Path(__file__).resolve().parents[2] / "tests" / "data" / "klmr_sun_jupiter_c3037.json",
        Path(__file__).resolve().parent / "data" / "klmr_sun_jupiter_c3037.json",
    ):
        if cand.exists():
            try:
                digitized = json.loads(cand.read_text(encoding="utf-8"))
                break
            except Exception:
                pass
    return dict(
        res=res, po_a=po_a, po_b=po_b, scan=None,
        names=("L1 Lyapunov (KLMR)", "L2 Lyapunov (KLMR)"),
        system="sun-jupiter",
        klmr=dict(mu=mu_klmr, C_klmr=c_klmr, C_halo=c_halo, digitized=digitized),
    )


def _check_rows(rows):
    from dataclasses import asdict
    return [{k: (float(v) if k in ("published", "halo") else v) for k, v in asdict(r).items()} for r in rows]


def published_check(key, progress=print):
    """One comparison of halo.checks, as plain data."""
    from . import checks
    return dict(key=key, rows=_check_rows(checks.run(key)))


def paper_job(key, progress=print):
    """Figure and comparison of one paper of halo.papers."""
    from . import papers
    r = papers.compute(key, progress)
    return {**r, "rows": _check_rows(r["rows"])}


# -------------------------------------------- multi-model fidelity comparison
def fidelity_compare_job(system="earth-moon", x0_syn=None, duration_days=19.7,
                         models=("cr3bp", "er3bp", "bcr4bp", "de440"),
                         epoch_utc="2028-10-01T00:00:00", mode="open_loop",
                         sync_epoch=True, e=None, nu0_deg=0.0, theta_s0_deg=0.0,
                         eps_bcr4bp=1.0, srp_am=0.02, kepler_center="secondary",
                         reference="cr3bp", progress=print):
    """Compare trajectories across Kepler / CR3BP / ER3BP / BCR4BP / DE440."""
    from . import fidelity as F
    return F.compare_models(
        system, x0_syn, duration_days, models=tuple(models), epoch_utc=epoch_utc,
        mode=mode, sync_epoch=sync_epoch, e=e, nu0_deg=nu0_deg,
        theta_s0_deg=theta_s0_deg, eps_bcr4bp=eps_bcr4bp, srp_am=srp_am,
        kepler_center=kepler_center, reference=reference,
        progress=progress,
    )


def fidelity_sweep_job(system="earth-moon", x0_syn=None, duration_days=19.7,
                       sweep_kind="nu0", n_points=19, e=None, nu0_deg=0.0,
                       theta_s0_deg=0.0, eps_bcr4bp=1.0, progress=print):
    """Sweep ER3BP (nu0, e) or BCR4BP (theta_s0, eps) against CR3BP."""
    from . import fidelity as F
    return F.sweep_model_parameter(
        system, x0_syn, duration_days, sweep_kind=sweep_kind, n_points=int(n_points),
        e=e, nu0_deg=nu0_deg, theta_s0_deg=theta_s0_deg, eps_bcr4bp=eps_bcr4bp,
        progress=progress,
    )




# ------------------------------------------------- Poincaré map
def poincare_map_job(system="earth-moon", C=3.15, section="periapsis", orbits=90, crossings=300, box=None, progress=print):
    """The map at one Jacobi constant (halo.poincare.compute), as arrays: `start` holds where each orbit begins in u and v."""
    from . import poincare as P
    progress(f"{orbits} orbits, {crossings} crossings each")
    m = P.compute(cr3bp_model(system), C, section, orbits=orbits, crossings=crossings, box=box)
    return dict(system=system, C=float(C), section=section, seeds=m.seeds, u=np.concatenate(m.u or [np.zeros(0)]), v=np.concatenate(m.v or [np.zeros(0)]),
                times=np.concatenate(m.times or [np.zeros(0)]), start=np.cumsum([0] + [len(q) for q in m.u]), regular=m.regular, ended=m.ended, growth=m.growth)


def resonant_orbits_job(system="earth-moon", C=3.15, section="periapsis", p=3, q=1, tubes=True, progress=print):
    """The p:q resonant orbits at one Jacobi constant, their points on the section and the manifold of the unstable ones."""
    from . import poincare as P
    progress(f"{p}:{q} resonant orbits")
    rows = []
    for o in P.resonant_orbits(cr3bp_model(system), C, p, q):
        r = dict(x0=o.orbit.x0, period=o.orbit.period, nu=o.nu, points=P.section_points(o.orbit, section), manifold=None)
        if tubes and not o.stable and len(r["points"]):
            progress(f"manifold of the unstable {p}:{q} orbit")
            r["manifold"] = np.column_stack(P.manifold(o, section))
        rows.append(r)
    return dict(system=system, C=float(C), section=section, p=p, q=q, orbits=rows)


def cycler_experiment(action,index=1,target=.01215,n=20,span=1e-5,progress=print,cancel=_noop):
    """Explore local continuation and section returns."""
    from . import cycler_study as lab
    if action=="returns":
        return lab.islands(index,span,progress,cancel)
    if action=="track":
        return lab.track(index,target,n,progress,cancel)
    raise ValueError(action)
