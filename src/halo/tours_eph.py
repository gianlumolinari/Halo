"""Moon tours refined on an ephemeris (planet-centred, linked arcs).

A patched-conic tour (halo.tours) assumes circular coplanar moons. Here the
same sequence of flybys is re-solved with the moons where a SPICE satellite
ephemeris puts them. Model:

* each flyby is still instantaneous and at the moon's centre (zero sphere of
  influence): the spacecraft position equals the moon's position at the flyby
  time, and the excess speed is the same before and after;
* between flybys the spacecraft moves either on a Kepler arc about the planet
  (``model="kepler"``) or under the planet's point mass and J2, the Sun and
  the moons that are not flown by on that leg (``model="perturbed"``).

Multiple shooting: the unknowns are the state at the middle of each leg and
the flyby times after the first. Each leg is propagated backwards and
forwards from its middle to the two flybys. Shooting from the middle is what
makes resonant legs solvable: targeting a return to the same point from the
flyby itself is singular, because after whole revolutions the position
depends on the departure velocity along one direction only.

Not modelled: the flyby as a finite hyperbola, the minimum flyby altitude as
a constraint (it is reported), manoeuvres, radiation pressure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import tours
from .propagate import kepler

# zonal J2 of the planets with moon systems here, with the equatorial radius
# [km] it goes with. Jupiter, Saturn, Uranus, Neptune and Mars: NSSDCA planetary
# fact sheets (read 19 Dec 2026); Earth: EGM96 value.
J2 = {"JUPITER": (1.4736e-2, 71492.0), "SATURN": (1.6298e-2, 60268.0), "URANUS": (3.34343e-3, 25559.0),
      "NEPTUNE": (3.411e-3, 24764.0), "MARS": (1.96045e-3, 3396.2), "EARTH": (1.08263e-3, 6378.137)}
GM_SUN = 1.32712440041e11


@dataclass
class Ephemeris:
    """Moon states relative to the planet, sampled from SPICE kernels and
    interpolated (cubic Hermite on position and velocity), so that no kernel
    stays loaded and the right-hand side is cheap.

    ``kernels``: leapseconds, satellite SPK and, for the Sun and the pole,
    a planetary SPK and a PCK. ``et0``, ``et1``: TDB seconds past J2000."""
    kernels: list
    planet: str
    et0: float
    et1: float
    step: float = 600.0
    frame: str = "ECLIPJ2000"
    system: tours.MoonSystem = field(init=False)

    def __post_init__(self):
        import spiceypy as sp
        from scipy.interpolate import CubicHermiteSpline
        self.system = tours.MoonSystem.system(self.planet)
        centre = self.system.planet
        self.ets = np.arange(self.et0, self.et1 + self.step, self.step)
        self._spl, self.sun, self.pole = {}, None, None
        files = [str(k) for k in self.kernels]
        for k in files:
            sp.furnsh(k)
        try:
            for name in self.system.moons:
                try:
                    st = np.array([sp.spkezr(name, t, self.frame, "NONE", centre)[0] for t in self.ets])
                except Exception:      # noqa: BLE001 (moon not in these kernels)
                    continue
                self._spl[name] = CubicHermiteSpline(self.ets, st[:, :3], st[:, 3:])
            try:
                s = np.array([sp.spkezr("SUN", t, self.frame, "NONE", centre)[0] for t in self.ets[::36]])
                self.sun = CubicHermiteSpline(self.ets[::36], s[:, :3], s[:, 3:])
            except Exception:          # noqa: BLE001 (no planetary ephemeris loaded)
                self.sun = None
            try:
                self.pole = np.asarray(sp.pxform("IAU_" + centre, self.frame, 0.5 * (self.et0 + self.et1)))[:, 2]
            except Exception:          # noqa: BLE001 (no PCK loaded)
                self.pole = None
            self._jd0 = float(sp.et2utc(self.et0, "J", 8)[3:])      # UTC Julian date of et0
        finally:
            for k in files:
                sp.unload(k)
        if not self._spl:
            raise ValueError(f"the kernels hold none of the moons of {centre}")

    def utc(self, et: float) -> str:
        """UTC of ``et`` to the second (no leap second inside the span assumed)."""
        from datetime import datetime, timedelta
        d = datetime(2000, 1, 1, 12) + timedelta(days=self._jd0 - 2451545.0, seconds=float(et) - self.et0)
        return (d + timedelta(microseconds=500000)).strftime("%Y-%m-%dT%H:%M:%S")

    def moons(self):
        return list(self._spl)

    def pos(self, moon: str, et: float) -> np.ndarray:
        return self._spl[moon.upper()](et)

    def state(self, moon: str, et: float) -> np.ndarray:
        s = self._spl[moon.upper()]
        return np.r_[s(et), s(et, 1)]

    # ------------------------------------------------------------ dynamics
    def acceleration(self, t, r, skip=()):
        """Planet point mass and J2, the Sun, and the moons not in ``skip``."""
        mu = self.system.gm
        rn = np.linalg.norm(r)
        a = -mu * r / rn**3
        if self.pole is not None and self.system.planet in J2:
            j2, re = J2[self.system.planet]
            z = float(r @ self.pole)
            k = 1.5 * j2 * mu * re**2 / rn**5
            a += k * ((5.0 * z * z / rn**2 - 1.0) * r - 2.0 * z * self.pole)
        for name, spl in self._spl.items():
            if name in skip:
                continue
            rm = spl(t)
            d = rm - r
            a += self.system[name].gm * (d / np.linalg.norm(d) ** 3 - rm / np.linalg.norm(rm) ** 3)
        if self.sun is not None:
            rs = self.sun(t)
            d = rs - r
            a += GM_SUN * (d / np.linalg.norm(d) ** 3 - rs / np.linalg.norm(rs) ** 3)
        return a

    def propagate(self, x, t0, t1, model="kepler", skip=(), rtol=1e-10):
        """State at t1 from state ``x`` at t0."""
        if t1 == t0:
            return np.asarray(x, float).copy()
        if model == "kepler":
            r, v = kepler(x[:3], x[3:], t1 - t0, self.system.gm)
            return np.r_[r[0], v[0]]
        from scipy.integrate import solve_ivp
        skip = tuple(s.upper() for s in skip)
        sol = solve_ivp(lambda t, y: np.r_[y[3:], self.acceleration(t, y[:3], skip)], (t0, t1), x,
                        method="DOP853", rtol=rtol, atol=rtol * np.array([1e3] * 3 + [1e-3] * 3))
        return sol.y[:, -1]


# ------------------------------------------------------------- initial guess


def _departure_velocity(eph: Ephemeris, moon: str, et: float, a: float, e: float, outbound: bool) -> np.ndarray:
    """Velocity of the planet orbit (a, e), in the moon's instantaneous orbit
    plane, at the moon's position. Where the orbit does not reach the moon's
    actual distance (eccentric moon), the radial speed is set to zero."""
    s = eph.state(moon, et)
    r, vm = s[:3], s[3:]
    rn = np.linalg.norm(r)
    rh = r / rn
    hh = np.cross(r, vm)
    hh /= np.linalg.norm(hh)
    th = np.cross(hh, rh)
    mu = eph.system.gm
    vt = np.sqrt(mu * a * (1.0 - e * e)) / rn
    vr = np.sqrt(max(0.0, mu * (2.0 / rn - 1.0 / a) - vt * vt)) * (1.0 if outbound else -1.0)
    return vt * th + vr * rh


def guess_from_legs(eph: Ephemeris, et0: float, legs: list[dict]) -> dict:
    """Initial guess from patched-conic legs. Each leg is a dict with ``moon``
    (the moon it leaves), ``moon_to`` (the moon it reaches; default the same),
    ``a``, ``e`` [km, -], ``time`` [s] and ``outbound`` (leaving the moon
    with positive radial speed; default True). Returns dict(moons, times, mid)."""
    times, moons, mid = [float(et0)], [legs[0]["moon"].upper()], []
    for leg in legs:
        t0 = times[-1]
        v = _departure_velocity(eph, leg["moon"], t0, leg["a"], leg["e"], leg.get("outbound", True))
        x0 = np.r_[eph.pos(leg["moon"], t0), v]
        mid.append(eph.propagate(x0, t0, t0 + 0.5 * leg["time"]))
        times.append(t0 + leg["time"])
        moons.append(leg.get("moon_to", leg["moon"]).upper())
    return dict(moons=moons, times=np.array(times), mid=np.array(mid))


def guess_from_pump_sequence(eph: Ephemeris, moon: tours.Moon, et0: float, seq: dict, outbound: bool = True) -> dict:
    """Initial guess for a single-moon resonance chain from ``tours.pump_sequence``."""
    legs = [dict(moon=moon.name, a=l["a"], e=l["e"], time=l["time"], outbound=outbound) for l in seq["legs"]]
    return guess_from_legs(eph, et0, legs)


# ---------------------------------------------------------------- refining


def _flyby_altitude(moon: tours.Moon, vin: np.ndarray, vout: np.ndarray) -> tuple[float, float]:
    """Turn angle between the two excess velocities and the periapsis altitude
    of the hyperbola that gives it at their mean speed."""
    a, b = np.linalg.norm(vin), np.linalg.norm(vout)
    turn = float(np.arccos(np.clip(vin @ vout / (a * b), -1.0, 1.0)))
    V = 0.5 * (a + b)
    if turn < 1e-12:
        return turn, np.inf
    rp = moon.gm / V**2 * (1.0 / np.sin(0.5 * turn) - 1.0)
    return turn, float(rp - moon.radius)


def refine(eph: Ephemeris, guess: dict, *, model: str = "kepler", pull: float = 1e-3,
           tol: float = 1e-9, max_iter: int = 60, alt_min: float = 0.0) -> dict:
    """Solve the linked-arc tour in the ephemeris model from an initial guess
    (``guess_from_legs``).

    Unknowns: the state at the middle of each leg and every flyby time but
    the first. Conditions: both ends of each leg at the position of the moon,
    and equal excess speed before and after each intermediate flyby. The
    conditions do not determine the tour uniquely: a resonant return belongs to
    a family of orbits with different crank angles. The sum of the squares of
    the scaled residuals is therefore minimised together with ``pull`` squared
    times the squared distance from the initial guess
    (``scipy.optimize.least_squares``, trust-region method), which selects a
    solution near the initial guess. The conditions are satisfied up to the
    residual returned as ``position_error`` and ``vinf_mismatch``. The Jacobian
    matrix is formed by central differences, leg by leg.

    Returns dict(converged, iterations, position_error [km], vinf_mismatch
    [km/s], times, mid, flybys, legs, model). Each flyby has moon, et, utc,
    vinf_in, vinf_out, turn, altitude, time_shift (against the guess) and
    feasible (altitude >= alt_min). Each leg has the osculating a, e, period
    and inclination to the moon's orbit plane at its middle."""
    sysm = eph.system
    moons = [m.upper() for m in guess["moons"]]
    L = len(moons) - 1
    t_guess = np.asarray(guess["times"], float)
    ref = sysm[moons[0]]
    Ls, Ts = ref.sma, ref.period / (2.0 * np.pi)
    Vs = Ls / Ts
    scale_x = np.r_[[Ls] * 3, [Vs] * 3]

    def unpack(z):
        mid = z[:6 * L].reshape(L, 6) * scale_x
        return mid, np.r_[t_guess[0], t_guess[0] + z[6 * L:] * Ts]

    def leg_ends(i, xm, ta, tb):
        skip = {moons[i], moons[i + 1]}
        tm = 0.5 * (ta + tb)
        return eph.propagate(xm, tm, ta, model, skip), eph.propagate(xm, tm, tb, model, skip)

    def residual(z, ends=None):
        mid, t = unpack(z)
        if ends is None:
            ends = [leg_ends(i, mid[i], t[i], t[i + 1]) for i in range(L)]
        res = []
        for i in range(L):
            res.append((ends[i][0][:3] - eph.pos(moons[i], t[i])) / Ls)
            res.append((ends[i][1][:3] - eph.pos(moons[i + 1], t[i + 1])) / Ls)
        for i in range(1, L):
            vm = eph.state(moons[i], t[i])[3:]
            res.append([(np.linalg.norm(ends[i - 1][1][3:] - vm) - np.linalg.norm(ends[i][0][3:] - vm)) / Vs])
        return np.concatenate([np.atleast_1d(r) for r in res]), ends

    def jacobian(z, r0, ends0):
        n = len(z)
        J = np.zeros((len(r0), n))
        for i in range(L):                       # a leg depends on its own state and its two times
            cols = list(range(6 * i, 6 * i + 6)) + [6 * L + k for k in (i - 1, i) if k >= 0]
            for c in cols:
                h = 1e-6
                zp = z.copy()
                zp[c] += h
                mid, t = unpack(zp)
                ends = list(ends0)
                ends[i] = leg_ends(i, mid[i], t[i], t[i + 1])
                # a time shared with the neighbouring leg moves that leg's end too
                for j in (i - 1, i + 1):
                    if 0 <= j < L and c >= 6 * L:
                        ends[j] = leg_ends(j, mid[j], t[j], t[j + 1])
                rp = residual(zp, ends)[0]
                zp[c] -= 2.0 * h                 # central difference
                mid, t = unpack(zp)
                ends = list(ends0)
                ends[i] = leg_ends(i, mid[i], t[i], t[i + 1])
                for j in (i - 1, i + 1):
                    if 0 <= j < L and c >= 6 * L:
                        ends[j] = leg_ends(j, mid[j], t[j], t[j + 1])
                J[:, c] = (rp - residual(zp, ends)[0]) / (2.0 * h)
        return J

    from scipy.optimize import least_squares
    z0 = np.r_[(np.asarray(guess["mid"], float) / scale_x).ravel(), (t_guess[1:] - t_guess[0]) / Ts]
    nc = 6 * L + (L - 1)
    cache = {}

    def fun(z):
        r, ends = residual(z)
        cache["z"], cache["r"], cache["ends"] = z.copy(), r, ends
        return np.r_[r, pull * (z - z0)]

    def jac(z):
        if "z" not in cache or not np.array_equal(cache["z"], z):
            fun(z)
        return np.vstack([jacobian(z, cache["r"], cache["ends"]), pull * np.eye(len(z))])

    sol = least_squares(fun, z0, jac=jac, method="trf", xtol=1e-13, ftol=1e-14, gtol=1e-13, max_nfev=max_iter)
    z = sol.x
    r, ends = residual(z)
    it, converged = int(sol.nfev), bool(sol.success)
    mid, t = unpack(z)
    pos_err = float(np.max(np.abs(r[:6 * L])) * Ls)
    vinf_err = float(np.max(np.abs(r[6 * L:nc])) * Vs) if L > 1 else 0.0
    flybys = []
    for i, name in enumerate(moons):
        vm = eph.state(name, t[i])[3:]
        vin = ends[i - 1][1][3:] - vm if i > 0 else None
        vout = ends[i][0][3:] - vm if i < L else None
        fb = dict(moon=name, et=float(t[i]), utc=eph.utc(float(t[i])), time_shift=float(t[i] - t_guess[i]),
                  vinf_in=float(np.linalg.norm(vin)) if vin is not None else np.nan,
                  vinf_out=float(np.linalg.norm(vout)) if vout is not None else np.nan,
                  turn=np.nan, altitude=np.nan, feasible=True)
        if vin is not None and vout is not None:
            fb["turn"], fb["altitude"] = _flyby_altitude(sysm[name], vin, vout)
            fb["feasible"] = bool(fb["altitude"] >= alt_min)
        flybys.append(fb)
    legs = []
    mu = sysm.gm
    for i in range(L):
        x = mid[i]
        rn, v2 = np.linalg.norm(x[:3]), x[3:] @ x[3:]
        a = 1.0 / (2.0 / rn - v2 / mu)
        h = np.cross(x[:3], x[3:])
        e = float(np.sqrt(max(0.0, 1.0 - (h @ h) / (mu * a))))
        s = eph.state(moons[i], t[i])
        hm = np.cross(s[:3], s[3:])
        inc = float(np.arccos(np.clip(h @ hm / np.linalg.norm(h) / np.linalg.norm(hm), -1.0, 1.0)))
        legs.append(dict(moon=moons[i], moon_to=moons[i + 1], a=float(a), e=e,
                         period=float(2.0 * np.pi * np.sqrt(a**3 / mu)), inc=inc, time=float(t[i + 1] - t[i])))
    return dict(converged=converged, iterations=it, position_error=pos_err, vinf_mismatch=vinf_err,
                times=t, mid=mid, flybys=flybys, legs=legs, model=model, moons=moons)


def refine_pump_sequence(kernels, planet: str, moon: str, vinf: float, period_start: float, period_target: float,
                         utc0: str, *, alt_min: float = 100.0, model: str = "perturbed",
                         outbound: bool = True) -> dict:
    """Design a single-moon resonance chain (``tours.pump_sequence``) and
    refine it on the ephemeris, starting with a flyby at ``utc0``. The Kepler
    solution is found first and used to start the perturbed one. Returns
    dict(patched, kepler, refined, ephemeris); ``refined`` is the Kepler
    result when ``model="kepler"``."""
    import spiceypy as sp
    sysm = tours.MoonSystem.system(planet)
    m = sysm[moon]
    seq = tours.pump_sequence(m, vinf, period_start, period_target, alt_min=alt_min, planet_radius=sysm.radius)
    if not seq["found"]:
        raise ValueError("no resonance chain reaches the target period (tours.pump_sequence)")
    files = [str(k) for k in kernels]
    sp.furnsh(files[0])
    try:
        et0 = sp.str2et(utc0)
    finally:
        sp.unload(files[0])
    eph = Ephemeris(files, planet, et0 - 2.0 * 86400.0, et0 + seq["total_time"] + 5.0 * 86400.0)
    g = guess_from_pump_sequence(eph, m, et0, seq, outbound)
    kep = refine(eph, g, model="kepler", alt_min=alt_min)
    out = kep
    if model != "kepler":
        out = refine(eph, dict(moons=kep["moons"], times=kep["times"], mid=kep["mid"]), model=model,
                     alt_min=alt_min)
        for fb, f0 in zip(out["flybys"], g["times"]):          # shifts against the patched design
            fb["time_shift"] = fb["et"] - float(f0)
    return dict(patched=seq, kepler=kep, refined=out, ephemeris=eph)


# satellite ephemeris file per planet, under <kernel folder>/tours/
SATELLITE_KERNELS = {"JUPITER": "noe-5-2023_20200101_20500101.bsp"}


def default_kernels(planet: str):
    """Kernel files for ``planet`` from the app's kernel folder (leapseconds,
    satellite ephemeris and, when present, planetary ephemeris and PCK), or
    None when the satellite ephemeris is not there."""
    from . import spice
    name = SATELLITE_KERNELS.get(planet.upper())
    base = spice.KERNEL_DIR
    if name is None or not (base / "tours" / name).is_file() or not (base / "naif0012.tls").is_file():
        return None
    return [base / "naif0012.tls", base / "tours" / name] + [base / f for f in ("de440s.bsp", "pck00011.tpc")
                                                             if (base / f).is_file()]
