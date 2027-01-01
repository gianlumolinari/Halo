"""Halo's results against published numbers.

    from halo import checks
    for r in checks.run("campagnola_costs"): print(r)

Each check computes the quantity again with Halo and returns rows with the
published value, Halo's value and the difference. The app shows them on the
page they belong to (Checks); `tests/test_checks.py` asserts the tolerances.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import constants as C

DATA = Path(__file__).resolve().parent / "data"
DAY = 86400.0


@dataclass
class Row:
    quantity: str
    published: float
    halo: float
    unit: str = ""
    digits: int = 4                       # decimals shown: those of the published number
    tol: float | None = None              # largest difference expected
    note: str = ""
    known: bool = False                   # a difference larger than allowed that the text of the check names

    @property
    def difference(self) -> float:
        return self.halo - self.published

    @property
    def ok(self) -> bool | None:
        return None if self.tol is None else abs(self.difference) <= self.tol


@dataclass
class Check:
    key: str
    page: str                             # class name of the page it belongs to
    title: str
    source: str                           # full reference
    what: str                             # what is computed, and any difference in the inputs; formulas in $LaTeX$
    fn: object = field(repr=False, default=None)


CHECKS: dict[str, Check] = {}


def check(key, page, title, source, what):
    def deco(fn):
        CHECKS[key] = Check(key, page, title, source, what, fn)
        return fn
    return deco


def run(key) -> list[Row]:
    return CHECKS[key].fn()


def for_page(page) -> list[Check]:
    return [c for c in CHECKS.values() if c.page == page]


# ------------------------------------------------------------------ one orbit about one body
@check("curtis_j2", "OrbitBasicsPage", "Drift of an orbit due to J₂",
       "Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), Examples 4.8 and 4.9",
       "Node and perigee drift of a 280 × 400 km orbit at 51.43°, and the inclination of a Sun-synchronous circular "
       "orbit with a period of 100 min. The constants of the book are used.")
def _curtis_j2():
    from . import orbit as O
    b = O.Body.get("EARTH", 0.0)
    b.mu, b.R, b.J2 = 398600.0, 6378.0, 1.08263e-3
    for a in ("J3", "J4"):
        if hasattr(b, a):
            setattr(b, a, 0.0)
    rp, ra = 6658.0, 6778.0
    d = O.secular_rates((rp + ra) / 2, (ra - rp) / (ra + rp), np.radians(51.43), b)
    a = (398600.0 * (6000.0 / (2 * np.pi)) ** 2) ** (1 / 3)
    n = np.sqrt(b.mu / a**3)
    inc = np.degrees(np.arccos(-2 * np.pi / (365.26 * DAY) / (1.5 * b.J2 * n * (b.R / a) ** 2)))
    rate = O.secular_rates(a, 0.0, np.radians(inc), b)[0]
    return [Row("Node drift", -5.181, np.degrees(d[0]) * DAY, "°/day", 3, 2e-3),
            Row("Perigee drift", 3.920, np.degrees(d[1]) * DAY, "°/day", 3, 2e-3),
            Row("Sun-synchronous altitude", 758.63, a - b.R, "km", 2, 0.02),
            Row("Sun-synchronous inclination", 98.43, inc, "°", 2, 0.01),
            Row("Node drift at that inclination", 1.991e-7 * 1e7, rate * 1e7, "10⁻⁷ rad/s", 3, 1e-3)]


# ------------------------------------------------------------------ interplanetary
@check("curtis_lambert", "TransferPage", "Lambert's problem",
       "Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), Example 5.2",
       "Velocities that connect two positions around the Earth in one hour, with $\\mu$ = 398,600 km³/s².")
def _curtis_lambert():
    from .orbit import lambert_between
    r1, r2 = [5000.0, 10000.0, 2100.0], [-14600.0, 2500.0, 7000.0]
    s = next(q for q in lambert_between(r1 + [0, 0, 0], 0.0, r2 + [0, 0, 0], 3600.0, 398600.0, 0) if q["direction"] == "prograde")
    return [Row(f"{n} velocity, {c}", p, float(v), "km/s", dg, 6e-5 if dg > 3 else 1e-3)
            for n, pub, vel in (("First", (-5.9925, 1.9254, 3.2456), s["v1"]), ("Second", (-3.3125, -4.1966, -0.38529), s["v2"]))
            for c, p, v, dg in zip("xyz", pub, vel, (4, 4, 4))]


@check("curtis_mars", "TransferPage", "Earth to Mars, 1996–1997",
       "Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), Example 8.8",
       "Launch on 7 November 1996, arrival on 12 September 1997. The book uses approximate planetary elements, Halo uses "
       "JPL's DE440 ephemeris, so differences of a few m/s are expected.")
def _curtis_mars():
    from . import constants as C
    from . import spice
    from .orbit import lambert_between
    e0, e1 = spice.utc2et("1996-11-07T00:00:00"), spice.utc2et("1997-09-12T00:00:00")
    A = spice.state("EARTH", e0, "SUN", "ECLIPJ2000")
    B = spice.state("MARS BARYCENTER", e1, "SUN", "ECLIPJ2000")
    s = min((q for q in lambert_between(A, e0, B, e1, C.GM["SUN"], 0) if q["direction"] == "prograde"), key=lambda q: q["total"])
    return [Row("Excess speed at the Earth", 3.1656, s["dv1"], "km/s", 4, 0.02),
            Row("Excess speed at Mars", 2.8852, s["dv2"], "km/s", 4, 0.02)]


# ------------------------------------------------------------------ moon tours
@check("campagnola_costs", "MoonToursPage", "Least and largest cost between moons",
       "Campagnola and Russell, Endgame Problem Part 1, J. Guid. Control Dyn. 33(2), 463–475 (2010), Table 1",
       "Circular orbit at 100 km (Titan 1,500 km) to circular orbit, by many small v-infinity leveraging manoeuvres "
       "(least) or a single transfer (largest). Moon data from the paper's Table A2.")
def _campagnola_costs():
    from . import endgame as E
    out = []
    for (a, b), t in E.TABLE_1.items():
        c = E.transfer_costs(E.TABLE_A2[a], E.TABLE_A2[b])
        out += [Row(f"{a} to {b}, least", t[0], c["dv_min"], "km/s", 2, 0.0051),
                Row(f"{a} to {b}, largest", t[1], c["dv_max"], "km/s", 2, 0.0051)]
    # Halo: 1.0052. Table A2 gives GM of Enceladus as 7 km³/s²; between 6.5 and 7.5 the cost changes by ±0.0035 km/s
    out[-1] = replace(out[-1], tol=0.0086, note="The paper rounds GM of Enceladus to 7 km³/s², which changes the largest cost from Tethys to Enceladus by up to 0.0035 km/s.")
    return out


@check("ross_scheeres", "MoonToursPage", "Energy kick of a distant moon flyby",
       "Ross and Scheeres, Multiple Gravity Assists, Capture, and Escape in the Restricted Three-Body Problem, SIAM J. Appl. Dyn. Syst. 6(3), 576–596 (2007), Sec. 2 and Figs. 3.1 and 6.1",
       "The energy that a moon gives to an orbit outside its own in one passage, to first order in the mass ratio: the angle from the moon to the closest point at which it is largest, and its size divided by $\\mu$. "
       "The $C$ of L2 is printed in the text. The other values were read from the curves of the figures, to about 0.00005 in the angle and 0.3 % in the size. "
       "The text also prints the angle for $a=1.35$, $C=3$, as 0.01. The caption of Fig. 3.1(a) gives $a=15$, and the curve agrees with that value.")
def _ross_scheeres():
    from .models import CR3BP
    from .tours3b import ecc_from_tisserand, kick
    mu = 5.667e-5                                            # Jupiter and Callisto
    moon = SimpleNamespace(gm=mu, planet_gm=1.0 - mu, sma=1.0)
    m = CR3BP(mu=mu)
    c2 = float(m.jacobi(np.r_[m.lagrange_points()["L2"], 0.0, 0.0, 0.0])) + mu * (1.0 - mu)

    def largest(a, C):
        e = ecc_from_tisserand(a, C)
        w = np.linspace(1e-5, 0.05, 101) * np.pi
        for _ in range(2):                                   # the second time around the largest one, 50 times finer
            f = -kick(moon, a, e, w, n=8001) / mu
            k = int(np.argmax(f))
            best = w[k] / np.pi, f[k]
            w = np.linspace(w[max(k - 1, 0)], w[min(k + 1, w.size - 1)], 101)
        return best

    rows = [Row("C of L2, Jupiter–Callisto, with the term μ(1 − μ)", 3.00618, c2, "", 5, 5e-6)]
    for a, C, angle, size in ((1.2, 3.0, 0.00728, 593.0), (1.35, 3.0, 0.01116, 252.2), (1.5, 3.0, 0.01421, 156.1),
                              (1.3, 2.99, 0.00631, 992.2), (1.4, 2.99, 0.00975, 401.1)):
        h = largest(a, C)
        rows += [Row(f"a = {a}, C = {C}: angle of the largest kick / π", angle, h[0], "", 5, 1e-4),
                 Row(f"a = {a}, C = {C}: largest kick / μ", size, h[1], "", 1, 0.006 * size)]
    return rows + [Row("a = 15, C = 3: largest kick / μ", 23.27, largest(15.0, 3.0)[1], "", 2, 0.05)]


@check("campagnola_europa", "MoonToursPage", "Endgame at Europa with three manoeuvres",
       "Campagnola and Russell, Endgame Problem Part 1, J. Guid. Control Dyn. 33(2), 463–475 (2010), Figs. 9–11",
       "v-infinity reduced from 1.8 km/s on the branches 3:2 (+, 1), 4:3 (+, 0) and 6:5 (+, 0) of Fig. 9. The second one is labelled 5:4 in the paper, but the "
       "paper's sum of 6 + 4 + 3 revolutions, its 1.16 km/s after the manoeuvre and its cost belong to 4:3; on 5:4 the manoeuvre would be about 107 m/s. The paper counts whole "
       "revolutions of Europa for the flight time, 13 of them or 46.2 days; Halo adds the exact times.")
def _campagnola_europa():
    from . import endgame as E
    eu = E.TABLE_A2["Europa"]
    v, dv, t = 1.8 / eu.v, [], 0.0
    for n, m, k in ((3, 2, 1), (4, 3, 0), (6, 5, 0)):
        r = E.vilm(v, n, m, k, long=True)
        v, t = r["v_low"], t + r["tof"] * eu.a / eu.v / DAY
        dv.append(r["dv"] * eu.v * 1e3)
    return [Row(f"Manoeuvre {i}", p, d, "m/s", 0, 1.0) for i, p, d in zip((1, 2, 3), (31, 59, 64), dv)] + [
        Row("Total", 154, sum(dv), "m/s", 0, 1.5), Row("Final v-infinity", 0.77, v * eu.v, "km/s", 2, 0.01),
        Row("Flight time", 46, t, "days", 0, 1.0)]


# ------------------------------------------------------------------ periodic orbits
def broucke_model():
    from .models import CR3BP
    e = CR3BP.system("earth-moon")
    return CR3BP(mu=0.012155092, lstar=e.lstar, tstar=e.tstar, primaries=e.primaries)


# printed lines: name, x0, speed, half period, stability index k, which of Halo's two indices is the planar one
BROUCKE_LINES = (("L1 orbit, no. 17", 0.758727924, 0.507149178, 2.303944467, 234.86048, 0),
                 ("L1 orbit, no. 30", 0.700000053, 0.638373705, 2.919180452, 122.20746, 0),
                 ("Family C orbit, no. 116", 0.960000022, -2.282360917, 3.953380345, -7.38388, 1))


def broucke_orbit(m, line):
    from .cr3bp import correct_symmetric
    _name, x, vy, h, _k, _i = line
    return correct_symmetric(m, np.array([x, 0, 0, 0, vy, 0.0]), h, fix="x")


@check("broucke_1968", "CR3BPPage", "Planar orbits about L1 and the Moon",
       "Broucke, Periodic Orbits in the Restricted Three-Body Problem with Earth–Moon Masses, JPL TR 32-1168 (1968), "
       "Sec. V.A and Tables 1 (family G) and 8 (family C)",
       "The motion close to L1, and three printed orbits: start from the printed position, correct the speed, and compare the half period, the speed and the "
       "stability index k (the trace of the in-plane part of the monodromy matrix minus 2). $\\mu = 0.012155099$ for L1 and $0.012155092$ for the tables, as printed.")
def _broucke():
    from .models import CR3BP
    m, out = broucke_model(), []
    L = CR3BP(mu=0.012155099, lstar=m.lstar, tstar=m.tstar, primaries=m.primaries)
    x = float(L.lagrange_points()["L1"][0])
    c = (1 - L.mu) / (x + L.mu) ** 3 + L.mu / (1 - L.mu - x) ** 3
    Oxx, Oyy = 1 + 2 * c, 1 - c                                    # second derivatives of the effective potential at L1
    s2 = np.roots([1.0, 4.0 - Oxx - Oyy, Oxx * Oyy]).real          # characteristic equation, in s^2
    al, be = np.sqrt(s2.max()), np.sqrt(-s2.min())
    out += [Row("L1: position", 0.836892919, x, "", 9, 2e-9), Row("L1: growth rate α", 2.93211180, al, "", 8, 2e-8),
            Row("L1: frequency β", 2.33442108, be, "", 8, 2e-8), Row("L1: period of the small ellipses", 2.69153896, 2 * np.pi / be, "", 8, 2e-8),
            Row("L1: ratio of the axes of the ellipses", 3.58655032, (be**2 + Oxx) / (2 * be), "", 8, 2e-8)]
    for line in BROUCKE_LINES:
        name, _x, vy, h, k, i = line
        o = broucke_orbit(m, line)
        out += [Row(f"{name}: initial speed", vy, o.x0[4], "", 7, 2e-6),
                Row(f"{name}: half period", h, o.period / 2, "", 7, 2e-6),
                Row(f"{name}: stability index", k, 2 * float(np.real(o.stability_indices()[i])), "", 5, 2e-3)]
    return out


def zimovan_family():
    """The L2 halo family from the bifurcation to close to the Moon, with the closest distance to the Moon's centre [km]
    and the two stability indices of each member."""
    from .cr3bp import halo_family
    from .models import CR3BP
    e = CR3BP.system("earth-moon")
    m = CR3BP(mu=e.mu, lstar=385692.5, tstar=377084.15268, primaries=e.primaries)
    fam = list(halo_family(m, "L2", n=220))
    rp = np.array([np.linalg.norm(o.states(4001).x[:, :3] - [1 - m.mu, 0, 0], axis=1).min() for o in fam]) * m.lstar
    nu = np.array([np.real(o.stability_indices()) for o in fam])
    for k in range(1, len(nu)):                                     # follow each index along the family
        if abs(nu[k] - nu[k - 1]).sum() > abs(nu[k, ::-1] - nu[k - 1]).sum():
            nu[k] = nu[k, ::-1]
    return dict(model=m, orbits=fam, rp=rp, nu=nu)


@check("zimovan_2020", "CR3BPPage", "Near-rectilinear halo orbits about L2",
       "Zimovan-Spreen, Howell and Davis, Near rectilinear halo orbits and nearby higher-period dynamical structures, "
       "Celest. Mech. Dyn. Astron. 132:28 (2020)",
       "Largest stability index of the near-rectilinear orbits, index at the start of the family, and closest distance to the Moon's centre of the orbits whose "
       "period is 2/9 and 1/4 of the synodic month (29.5 days), "
       "rounded in the paper. The paper does not print its units; 385,692.5 km and 377,084.15 s are assumed here, values "
       "common in the authors' other work. JPL's catalogue and the rest of Halo use 389,703 km and 382,981 s, which give 2,919 "
       "and 5,305 km for the same periods: distances in km depend on the units chosen, the stability indices do not.")
def _zimovan():
    f = zimovan_family()
    m, rp, nu = f["model"], f["rp"], np.abs(f["nu"]).max(axis=1)
    T = np.array([o.period for o in f["orbits"]]) * m.tstar / DAY
    o = np.argsort(rp)
    T, rp, nu = T[o], rp[o], nu[o]
    use = (rp > 1840) & (rp < 17000)                                # the near-rectilinear part
    i = np.flatnonzero(use)[np.argmax(nu[use])]
    c = np.polyfit(rp[i - 2:i + 3] - rp[i], nu[i - 2:i + 3], 2)     # its maximum lies between two members
    out = [Row("Largest stability index of the near-rectilinear orbits", 1.69, float(c[2] - c[1] ** 2 / (4 * c[0])), "", 2, 0.0051),
           Row("Stability index where the family starts", 606.11, float(nu[-1]), "", 2, 0.15,
               "Halo's first member is a small step away from the start of the family.")]
    use = (rp > 1700) & (rp < 17000)
    T, rp = T[use], rp[use]
    k = np.argsort(T)
    return out + [Row(f"{name}: closest distance", r, float(np.interp(per, T[k], rp[k])), "km", 0, 30.0)
                  for name, per, r in (("9:2 orbit", 29.5 * 2 / 9, 3150.0), ("4:1 orbit", 29.5 / 4, 5600.0))]


# printed lines: name, mu, x, z, velocity in y, second stability parameter, half period. None: printed as -0.10094872644, a misprint
GOMEZ_LINES = (("Sun–(Earth+Moon) L1", 0.3040357143e-5, -0.999837825844, -0.3017484368e-2, 0.4220329826e-1, None, 1.14369183704),
               ("Sun–(Earth+Moon) L2", 0.3040357143e-5, -1.00017447374, -0.2997772215e-2, -0.4230266200e-1, -1.0507775776, 1.1483055703),
               ("Earth–Moon L1", 0.012150668, -0.871955999839, 0.190171717932, -0.237271805283, -0.75442706734, 1.11504012900),
               ("Earth–Moon L2", 0.012150668, -0.912788259977, 0.207164259496, -0.154417672012, -4.65895383148, 0.91586251842))


def gomez_bifurcation(line):
    """The halo orbit near a printed one at which one stability parameter lambda + 1/lambda equals 2, and the other parameter."""
    from scipy.optimize import brentq

    from .cr3bp import correct_symmetric
    from .models import CR3BP
    _name, mu, x, z, vy, _tr, h = line
    m = CR3BP(mu=mu, lstar=1.0, tstar=1.0)

    def orbit(q):                                                   # the book has the smaller primary at negative x
        return correct_symmetric(m, np.array([-x, 0, q, 0, -vy, 0.0]), h, fix="z")

    def product(q):                                                 # (Tr1 - 2)(Tr2 - 2), from the traces of M and of its square
        M = orbit(q).monodromy
        s = np.trace(M) - 2
        return (s * s + 2 - np.trace(M @ M)) / 2 - 2 * s + 2
    o = orbit(brentq(product, 0.999 * z, 1.001 * z, xtol=1e-15, rtol=1e-13))
    return o, float(np.trace(o.monodromy)) - 4.0


@check("gomez_2001", "CR3BPPage", "Bifurcations of the halo families",
       "Gómez, Llibre, Martínez and Simó, Dynamics and Mission Design Near Libration Points, Vol. I, World Scientific (2001), Table 2.19",
       "Halo orbits at which one of the two stability parameters $\\mathrm{Tr} = \\lambda + 1/\\lambda$ equals 2, where another family can branch off. Halo searches each family for this "
       "condition near the printed orbit and compares the initial state, the half period and the other parameter. Signs as in the book, which has the smaller primary at negative $x$. "
       "The second parameter of the first orbit is not compared.")
def _gomez():
    out = []
    for line in GOMEZ_LINES:
        name, _mu, x, z, vy, tr, h = line
        o, second = gomez_bifurcation(line)
        out += [Row(f"{name}: x", x, -o.x0[0], "", 10, 1e-9), Row(f"{name}: z", z, o.x0[2], "", 10, 1e-9),
                Row(f"{name}: velocity in y", vy, -o.x0[4], "", 10, 2e-9), Row(f"{name}: half period", h, o.period / 2, "", 9, 2e-8)]
        if tr is not None:
            out.append(Row(f"{name}: second stability parameter", tr, second, "", 7, 1e-6))
    return out


# printed columns: name, symmetry, x, z, vy, vz, period, Jacobi constant, real parts of the multipliers 3 and 5
DICHMANN_LINES = (("Planar", "xz", -0.84094370, 0.0, 0.25043310, 0.0, 6.27459754, 3.04158388, 0.7172, 0.9922),
                  ("Reflection", "xz", -0.74257943, 0.31004867, 0.06950217, 0.0, 6.26105536, 3.05024235, 0.8097, 0.9997),
                  ("Axial", "x-axis", -0.85249293, 0.0, 0.33447503, -0.21472796, 6.27964378, 2.93303141, 0.7194, 0.9907))


@check("dichmann_2013", "CR3BPPage", "Orbits near the 3:1 resonance with the Moon",
       "Dichmann, Lebois and Carrico, Dynamics of orbits near 3:1 resonance in the Earth–Moon system, J. Astronaut. Sci. 60, 51–86 (2013), Table 1",
       "Three periodic orbits studied for the extended mission of IBEX: one in the plane of the Moon's orbit, one symmetric about the $xz$ plane and one symmetric about the $x$ axis. Halo starts "
       "from the printed $x$, corrects the other components, and compares the state, the period, the Jacobi constant and the Floquet multipliers, for $\\mu = 0.0121505$ as printed. "
       "Multiplier 6 is the reciprocal or the conjugate of multiplier 5. The tolerance of the states allows for the convergence of the printed orbits, which is not stated.")
def _dichmann():
    from .cr3bp import correct_symmetric
    from .models import CR3BP
    m, out = CR3BP(mu=0.0121505, lstar=1.0, tstar=1.0), []
    for name, sym, x, z, vy, vz, T, C, m3, m5 in DICHMANN_LINES:
        o = correct_symmetric(m, np.array([x, 0, z, 0, vy, vz]), T / 2, sym=sym, fix="x")
        lam = np.linalg.eigvals(o.monodromy)
        far = lam[np.argsort(np.abs(lam - 1))]                      # two trivial ones, the pair close to 1, the other pair
        states = [("z", z, o.x0[2])] * (z != 0) + [("velocity in y", vy, o.x0[4])] + [("velocity in z", vz, o.x0[5])] * (vz != 0)
        out += [Row(f"{name}: {q}", p, h, "", 8, 5e-7) for q, p, h in states]
        out += [Row(f"{name}: period", T, o.period, "", 8, 5e-7), Row(f"{name}: Jacobi constant", C, o.jacobi, "", 8, 5e-7),
                Row(f"{name}: multiplier 3, real part", m3, float(far[4].real), "", 4, 1e-4),
                Row(f"{name}: multiplier 5, real part", m5, float(far[2:4].real.min()), "", 4, 1e-4)]
    return out


# printed lines: table and number of the orbit, x, z, velocity in y, half period, P, Q. None: not compared, see the text and tests/test_checks.py
GOMEZ_FAMILIES = {
    "Sun–(Earth+Moon)": (0.3040357143e-5, (
        ("L1, orbit 4", -0.995429337720, -0.490160816125e-2, 0.211001081385e-1, 1.48534639931, 287.327766978, -0.0212462018367),
        ("L1, orbit 9", -0.998466708152, -0.459377233684e-2, 0.310048536959e-1, 1.35271525987, 35.5358672291, -2.00015072309),
        ("L1, orbit 13", -1.00001353735, -0.241068407176e-2, 0.478413630609e-1, 1.06302991555, 0.466767561136, -2.02976496030),
        ("L2, orbit 4", -1.00522538832, -0.464310896952e-2, -0.193059074154e-1, 1.51330206611, 406.000866425, 0.56205519726),
        ("L2, orbit 7", -1.00151252067, -0.453806252323e-2, -0.312210555816e-1, 1.35804693037, 34.7350918908, -1.99952411156),
        ("L2, orbit 11", -1.00001497688, -0.248955439366e-2, -0.469651397961e-1, 1.07896334280, 0.385216611075, -1.73260180417))),
    "Earth–Moon": (0.012150668, (
        ("L1, orbit 5", -0.829443928469, 0.110441386023, -0.225927098203, 1.39376722421, 436.658437097, 0.247977160058),
        ("L1, orbit 9", -0.842890321377, 0.164379682543, -0.263588135045, 1.33269668405, 49.3122748992, -2.00024359104),
        ("L1, orbit 13", -0.871454972056, 0.189960961862, -0.238060510612, 1.11839309017, 2.12621230448, -0.726145184038),
        ("L1, orbit 35", 0.845786038723, 0.266926831825e-4, -2.02847382748, 1.41468119506, 1.99999963694, -4.77004389318),
        ("L2, orbit 4", -1.14898661205, 0.148379569759, 0.218859772746, 1.59274289022, 203.972501748, -0.0385187895865),
        ("L2, orbit 8", -1.10927532844, 0.194659883984, 0.221098276276, 1.38129806077, 22.6223730362, -2.00005787632),
        ("L2, orbit 13", -1.06840929028, 0.201301069799, 0.183883790846, 1.08183346495, -0.168760225111, -2.04412831256),
        ("L2, orbit 17", -0.991607395535, 0.132905896838, 0.0234786807020, 0.462158993417, 1.71183090455, None),
        ("L3, orbit 4", 1.37330374763, 1.13567556433, -1.03342200395, 3.11603903077, 2.54976896047, 1.99845904519),
        ("L3, orbit 8", 0.177126868837, 1.91759215405, -0.130174637369, 2.98552695588, 1.99806123683, 1.89249817405)))}


def stability_parameters(M):
    """lambda + 1/lambda of the two non-trivial pairs, from the traces of the monodromy matrix and of its square."""
    a = 2 - np.trace(M)
    return np.sort(np.roots([1.0, a, (a * a + 2 - np.trace(M @ M)) / 2 - 2]).real)[::-1]


def _gomez_family(system):
    from .cr3bp import correct_symmetric
    from .models import CR3BP
    mu, lines = GOMEZ_FAMILIES[system]
    m, out = CR3BP(mu=mu, lstar=1.0, tstar=1.0), []
    for name, x, z, vy, h, p, q in lines:                           # the book has the smaller primary at negative x
        o = correct_symmetric(m, np.array([-x, 0, z, 0, -vy, 0.0]), h, fix="x")
        out += [Row(f"{name}: z", z, o.x0[2], "", 10, 1e-8), Row(f"{name}: velocity in y", vy, -o.x0[4], "", 10, 1e-8),
                Row(f"{name}: half period", h, o.period / 2, "", 9, 1e-8)]
        P, Q = stability_parameters(o.monodromy)
        out.append(Row(f"{name}: stability parameter P", p, float(P), "", 6, 1e-5))
        if q is not None:
            out.append(Row(f"{name}: stability parameter Q", q, float(Q), "", 6, 1e-5))
    return out


GOMEZ_TEXT = ("The orbits that the book plots. Halo starts from the printed $x$, corrects the other components, and compares the state, the half period and the two stability parameters "
              "$P$ and $Q$, each $\\lambda + 1/\\lambda$ of one pair of multipliers. Signs as in the book, which has the smaller primary at negative $x$. ")


@check("gomez_halo_sun_earth", "CR3BPPage", "Halo families of the Sun–Earth problem",
       "Gómez, Llibre, Martínez and Simó, Dynamics and Mission Design Near Libration Points, Vol. I, World Scientific (2001), Tables 2.13 and 2.14",
       GOMEZ_TEXT + "$\\mu = 0.3040357143 \\cdot 10^{-5}$.")
def _gomez_halo_sun_earth():
    return _gomez_family("Sun–(Earth+Moon)")


@check("gomez_halo_earth_moon", "CR3BPPage", "Halo families of the Earth–Moon problem",
       "Gómez, Llibre, Martínez and Simó, Dynamics and Mission Design Near Libration Points, Vol. I, World Scientific (2001), Tables 2.15, 2.16 and 2.17",
       GOMEZ_TEXT + "$\\mu = 0.012150668$. The parameter $Q$ of orbit 17 about L2 is not compared.")
def _gomez_halo_earth_moon():
    return _gomez_family("Earth–Moon")


@check("barrabes_points", "CR3BPPage", "Collinear equilibrium points",
       "Barrabés and Mikkola, Families of periodic horseshoe orbits in the restricted three-body problem, Astron. Astrophys. 432, 1115–1129 (2005), Table 1",
       "Position and Jacobi constant of the three collinear points for two mass parameters. The paper has the smaller primary at negative $x$, its $L_1$ and $L_2$ are Halo's $L_2$ and $L_1$, "
       "and its Jacobi constant includes the term $\\mu(1-\\mu)$. Names and values are given as in the paper.")
def _barrabes_points():
    from .models import CR3BP
    out = []
    for label, mu, lines in (("μ = 10⁻⁴", 1e-4, (("L1", "L2", -1.0324251917, 3.008955890917), ("L2", "L1", -0.9680652061, 3.009089235145), ("L3", "L3", 1.0000416667, 3.000199989791))),
                             ("Sun–(Earth+Moon)", 0.304018792e-5, (("L1", "L2", -1.010074939199, 3.000896881934), ("L2", "L1", -0.989986240081, 3.000900935559),
                                                                  ("L3", "L3", 1.000001266745, 3.000006080366)))):
        m = CR3BP(mu=mu, lstar=1.0, tstar=1.0)
        for name, ours, x, C in lines:
            X = float(np.ravel(m.lagrange_points()[ours])[0])
            out += [Row(f"{label}, {name}: x", x, -X, "", 10, 2e-10), Row(f"{label}, {name}: Jacobi constant", C, float(m.jacobi(np.array([X, 0, 0, 0, 0, 0.0]))) + mu * (1 - mu), "", 12, 2e-12)]
    return out


@check("barrabes_horseshoe", "CR3BPPage", "Horseshoe orbits",
       "Barrabés and Mikkola, Families of periodic horseshoe orbits in the restricted three-body problem, Astron. Astrophys. 432, 1115–1129 (2005), Table 2",
       "The orbit of least eccentricity of each of the families A, B and C, for $\\mu = 10^{-4}$. The orbits last up to 66 revolutions of the primaries. Halo starts from the printed $x$, corrects the velocity, and compares "
       "it with the period, the Jacobi constant and the planar stability parameter $\\lambda + 1/\\lambda$. The Jacobi constant of the paper includes the term $\\mu(1-\\mu)$.")
def _barrabes_horseshoe():
    from .cr3bp import correct_symmetric
    from .models import CR3BP
    mu, out = 1e-4, []
    m = CR3BP(mu=mu, lstar=1.0, tstar=1.0)
    for name, C, T, x, vy, s, digits, tol in (("A(6)", 3.000384180205, 66.09063002, 1.015982828023, -0.023879698526, 1.994651789393, 7, 1e-6),
                                              ("B(5)", 3.001100061306, 35.76145941, 1.035516752285, -0.052814311462, -0.116081477939, 7, 1e-6),
                                              ("C(4)", 3.002112554758, 17.54131489, 1.052217067968, -0.077360889657, 2150.3965, 4, 2e-4)):
        o = correct_symmetric(m, np.array([-x, 0, 0, 0, -vy, 0.0]), np.pi * T, fix="x", tol=1e-11)
        plane = o.monodromy[np.ix_((0, 1, 3, 4), (0, 1, 3, 4))]
        out += [Row(f"{name}: velocity in y", vy, -o.x0[4], "", 11, 2e-11), Row(f"{name}: period, in revolutions of the primaries", T, o.period / (2 * np.pi), "", 8, 2e-8),
                Row(f"{name}: Jacobi constant", C, o.jacobi + mu * (1 - mu), "", 12, 2e-12), Row(f"{name}: planar stability parameter", s, float(np.trace(plane)) - 2, "", digits, tol)]
    return out


# printed lines: x, z, velocity in y, velocity in z, period
OSHIMA_LINES = ((0.812709030, 0, -1.94490125, 0, 2.75149510), (-1.17391304, 0, 1.97270464, 0, 6.26067341), (0.311036789, 0, -2.59118566, 0, 6.34524340),
                (-1.17391304, 0, 2.04255911, 0, 6.24997582), (-1.17391304, 0, 2.10807126, 0, 3.51465476), (0.921317268, 0, -2.03329970, 0.133333333, 6.29988560),
                (-1.15754856, 0.14, 1.97093249, 0, 6.39841842), (0.880822285, 0.11, -2.06341968, 0, 6.77545909), (-1.12738404, 0, 2.06657997, 0.133333333, 6.84238502),
                (-1.01262286, 0, 1.86969545, 0.5, 6.33176043), (-1.00027085, 0, 1.07364225, 1.0, 6.25629646), (-1.67549069, 0, 1.72704292, 0.433333333, 6.26454251),
                (-0.980681162, 0.18, 2.01793883, 0, 6.29732696), (-1.19786182, 0.93, 1.76762026, 0, 6.37370218), (-0.0173056267, 0.22, 2.83649588, 0, 6.33644612))


@check("oshima_2022", "CR3BPPage", "Retrograde co-orbital orbits of the Earth–Moon problem",
       "Oshima, 3D stable and weakly unstable periodic orbits around the Earth near the retrograde co-orbital resonance with the Moon, Astrophys. Space Sci. 367, 42 (2022), Table 3",
       "All fifteen orbits of the table: five in the plane of the Moon's orbit, five symmetric about the $x$ axis and five about the $xz$ plane, up to nearly polar ones. Halo holds the printed $x$ of a planar orbit, "
       "or the printed $z$ or $\\dot z$ of a spatial one, corrects the other components, and compares them with the period. $\\mu = 0.0121506683$, from Topputo (2013), to which the paper refers for its constants.")
def _oshima():
    from .cr3bp import correct_symmetric
    from .models import CR3BP
    m, out = CR3BP(mu=0.0121506683, lstar=1.0, tstar=1.0), []
    for i, (x, z, vy, vz, T) in enumerate(OSHIMA_LINES, 1):
        o = correct_symmetric(m, np.array([x, 0, z, 0, vy, vz], float), T / 2, sym="x-axis" if vz else "xz", fix="vz" if vz else "z" if z else "x")
        if z or vz:
            out.append(Row(f"Orbit {i}: x", x, o.x0[0], "", 8, 1e-8))
        out += [Row(f"Orbit {i}: velocity in y", vy, o.x0[4], "", 8, 1e-8), Row(f"Orbit {i}: period", T, o.period, "", 8, 1e-8)]
    return out


@check("kumar_2021", "PoincarePage", "Resonant orbits of the Jupiter–Europa problem",
       "Kumar, Anderson and de la Llave, High-order resonant orbit manifold expansions for mission design in the planar circular restricted 3-body problem, arXiv:2109.14800 (2021), Table 1",
       "Unstable orbits in exterior resonance with Europa at $C = 3.0024$. Halo starts from the printed $x$, corrects the velocity, and compares it with the period, the Jacobi constant and the "
       "unstable eigenvalue of the monodromy matrix. $\\mu = 2.5266448850435028 \\cdot 10^{-5}$, as in the paper.")
def _kumar():
    from .cr3bp import correct_symmetric
    from .models import CR3BP
    m, out = CR3BP(mu=2.5266448850435028e-5, lstar=1.0, tstar=1.0), []
    for name, x, vy, T, lam in (("3:4", -1.391929713356257, 0.609863420586548, 25.338526603095760, 88.175093899915780),
                                ("5:6", -1.231240907544348, 0.371411618064504, 38.328135171743014, 795.8835769446018)):
        o = correct_symmetric(m, np.array([x, 0, 0, 0, vy, 0.0]), T / 2, fix="x", tol=1e-11)
        out += [Row(f"{name}: velocity in y", vy, o.x0[4], "", 12, 1e-11), Row(f"{name}: period", T, o.period, "", 9, 1e-8), Row(f"{name}: Jacobi constant", 3.0024, o.jacobi, "", 11, 1e-11),
                Row(f"{name}: unstable eigenvalue", lam, float(np.abs(np.linalg.eigvals(o.monodromy)).max()), "", 5, 2e-4)]
    return out


# printed lines: family, Jacobi constant, x, velocity in y, period, the pair of multipliers with a rational angle and that angle / 2 pi. None: not compared
AYDIN_LINES = (
    ("g", 4.61076708, 0.27482506, 1.70093381, 1.14495, "spatial", 1 / 5), ("g", 4.27892454, 0.30115821, 1.62301941, 1.41824, "spatial", 1 / 4),
    ("g", 3.87661638, 0.32764501, 1.59674819, 1.88441, "spatial", 1 / 3), ("g", 3.05747078, 0.31084341, 1.91481277, None, "spatial", 1 / 2),
    ("f", 1.85814713, 0.33473167, -2.110195, 1.05798, "spatial", 6 / 7), ("f", 1.35929329, 0.38953765, -2.056749, 1.29459, "spatial", 5 / 6),
    ("f", 0.75514105, 0.48121754, -2.023782, 1.70487, "spatial", 4 / 5), ("f", 0.01538803, 0.65507201, -2.079680, None, "planar", 2 / 3),
    ("f", -0.9745559, 1.02352062, -2.464016, 4.04268, "spatial", None), ("f", -1.3789005, 1.18705433, -2.700192, 4.56284, "spatial", 5 / 6),
    ("f", -1.4116179, 1.19987901, -2.719849, None, "planar", 2 / 3))


@check("aydin_2025", "OwnTrajectoryPage", "Periodic orbits of Hill's problem",
       "Aydin and Batkhin, Studying network of symmetric periodic orbit families of the Hill problem via symplectic invariants, Celest. Mech. Dyn. Astron. 137, 12 (2025), Table 3",
       "The members of the prograde family $g$ and of the retrograde family $f$ for which the table gives a rational rotation angle. Halo starts from the printed $x$, corrects the velocity, and compares it with "
       "the period, the Jacobi constant $\\Gamma = 3x^2 + 2/r - v^2$ and the cosine of the rotation angle, $(\\lambda + 1/\\lambda)/2$ for the planar or the spatial pair of multipliers. "
       "Three periods and one angle of the table are not compared.")
def _aydin():
    from .cr3bp import correct_symmetric
    from .models import Hill
    m, out = Hill(), []
    for fam, G, x, vy, T, pair, turn in AYDIN_LINES:
        guess = T or {0.31084341: 2.9454, 0.65507201: 2.5042, 1.19987901: 4.5986}[x]
        o = correct_symmetric(m, np.array([x, 0, 0, 0, vy, 0.0]), guess / 2, fix="x", tol=1e-11)
        spatial = float(o.monodromy[2, 2] + o.monodromy[5, 5])
        cosine = spatial / 2 if pair == "spatial" else (float(np.trace(o.monodromy)) - spatial - 2) / 2
        name = f"{fam}, x = {x:.4f}"
        out.append(Row(f"{name}: velocity in y", vy, o.x0[4], "", 6, 5e-6))
        if T:
            out.append(Row(f"{name}: period", T, o.period, "", 5, 1.1e-5))
        out.append(Row(f"{name}: Jacobi constant", G, 3 * x * x + 2 / x - float(o.x0[4]) ** 2, "", 5, 2e-5))
        if turn:
            out.append(Row(f"{name}: cosine of the {pair} rotation angle", float(np.cos(2 * np.pi * turn)), cosine, "", 5, 1e-5))
    return out


@check("jpl_catalogue", "CR3BPPage", "Orbits of the JPL catalogue",
       "JPL Three-Body Periodic Orbit Catalog, ssd.jpl.nasa.gov/tools/periodic_orbits.html (values read in 2026)",
       "Correct a rounded copy of the catalogue's initial state (three decimals) and compare period and Jacobi constant.")
def _jpl_catalogue():
    from .cr3bp import correct_symmetric
    from .models import CR3BP
    cat = json.loads((DATA / "jpl_periodic_subset.json").read_text(encoding="utf-8"))
    out = []
    for key, name, fix in (("halo-1-N", "L1 halo", "z"), ("lyapunov-1-None", "L1 Lyapunov", "x"), ("dro-None-None", "Distant retrograde", "x")):
        d = cat[key]
        m = CR3BP(mu=float(d["system"]["mass_ratio"]), lstar=float(d["system"]["lunit"]), tstar=float(d["system"]["tunit"]))
        row = [float(v) for v in d["data"][len(d["data"]) // 2]]
        s = np.array(row[:6])
        i = 2 if fix == "z" else 0
        start = np.round(s, 3)
        start[i] = s[i]
        o = correct_symmetric(m, start, row[7] / 2, fix=fix)
        out += [Row(f"{name}: period", row[7], o.period, "", 8, 1e-7), Row(f"{name}: Jacobi constant", row[6], o.jacobi, "", 8, 1e-7)]
    return out


# ------------------------------------------------------------------ connections
def klmr_reference():
    """μ, C and the points read from Fig. 22(b) of Koon et al. (2000)."""
    return json.loads((DATA / "klmr_sun_jupiter_c3037.json").read_text(encoding="utf-8"))


@check("klmr_2000", "ConnectionsPage", "Heteroclinic connection, Sun–Jupiter",
       "Koon, Lo, Marsden and Ross, Heteroclinic connections between periodic orbits and resonance transitions in celestial "
       "mechanics, Chaos 10(2), 427–469 (2000), Fig. 22(b)",
       "Planar connection from an L1 to an L2 Lyapunov orbit at $C = 3.037$, which is smaller by $\\mu(1-\\mu)$ in Halo. The points on "
       "the section $x = 1-\\mu$ were read from the figure, to about ±0.0004 in $y$ and ±0.008 in $\\dot y$.")
def _klmr():
    from . import cr3bp
    from .models import CR3BP
    from .propagate import section
    ref = klmr_reference()
    mu = ref["mu"]
    m = CR3BP(mu=mu, lstar=7.785e8, tstar=float(np.sqrt(7.785e8**3 / 1.26713e11)), primaries=("SUN", "JUPITER"))
    Cm = ref["C_klmr"] - mu * (1 - mu)
    a = cr3bp.lyapunov_family(m, "L1", n=60).at_jacobi(Cm)
    b = cr3bp.lyapunov_family(m, "L2", n=60).at_jacobi(Cm)
    kw = dict(point=(1 - mu, 0.0, 0.0), events=[section(0, 1 - mu, 0)], n=300, t_max=8.0, max_events=3)
    Wu, Ws = cr3bp.manifold_toward(a, stable=False, **kw), cr3bp.manifold_toward(b, stable=True, **kw)
    got = sorted((c.x_patch_a[1], c.x_patch_a[4]) for c in cr3bp.heteroclinic(Wu, Ws, k_u=2, k_s=2))
    out = []
    tol = ref["digitised"]["uncertainty"]
    for i, ((y, yd), (yr, ydr)) in enumerate(zip(got, sorted(map(tuple, ref["digitised"]["points"]))), 1):
        out += [Row(f"Connection {i}: y", yr, y, "", 4, tol["y"]), Row(f"Connection {i}: ẏ", ydr, yd, "", 3, tol["ydot"])]
    out[0] = replace(out[0], note="The paper draws these points without printing their coordinates; they were read from Fig. 22(b).")
    return out


# ------------------------------------------------------------------ reaching an orbit of the three-body problem
@check("parker_transfers", "OrbitTransferPage", "From low Earth orbit to halo orbits near the Moon",
       "Parker and Anderson, Low-Energy Lunar Trajectory Design, JPL Deep Space Communications and Navigation Series (2013), "
       "Tables 3-3, 3-4 and 3-11",
       "Two manoeuvres parallel to the velocity: the departure from a circular orbit at 185 km, and the insertion into the stable manifold of a northern L1 or southern L2 halo orbit. "
       "The book names an orbit by $x_0$, a point on it by $\\tau$ and gives the time on the manifold; Halo selects the transfer with the smallest Δv within 0.012 of "
       "$\\tau$ and a quarter of a day of that time. The book's values for the Earth and for $\\mu$ are used.")
def _parker_transfers():
    from . import cr3bp
    from . import orbit_transfer as ot
    from .models import CR3BP
    from .propagate import propagate
    gm, mu, L = 398600.433, 0.0121505856, 384400.0
    m = CR3BP(mu=mu, lstar=L, tstar=np.sqrt(L**3 * (1.0 - mu) / gm))
    out = []
    cases = {("L1", "N"): ((320569, 0.543, 0.7, 3670.3, 30.0), (335440, 0.566, 0.8, 3624.5, 47.7), (350325, 0.500, 1.3, 4073.9, 8.6),
                           (317035, 0.281, 20.1, 3643.0, 5.0), (318745, 0.453, 22.6, 3623.4, 7.5)),
             ("L2", "S"): ((382074, 0.547, 0.6, 3947.7, 19.0), (412311, 0.506, 0.3, 4032.8, 12.1), (430202, 0.506, 0.2, 4109.9, 2.0))}
    for (point, side), rows in cases.items():
        fam = []
        for o in cr3bp.halo_family(m, point, branch=side, n=120):        # every orbit from its crossing of y = 0 with vy > 0
            x = o.x0 if o.x0[4] > 0 else propagate(m, o.x0, 0.0, o.period / 2).xf
            fam.append((x * np.array([1, 0, 1, 0, 1, 0]), o.period))
        for x0, tau, coast, total, inc in rows:
            a, b = next((a, b) for a, b in zip(fam[:-1], fam[1:]) if (a[0][0] * L - x0) * (b[0][0] * L - x0) <= 0)
            w = (x0 / L - a[0][0]) / (b[0][0] - a[0][0])
            o = cr3bp.correct_symmetric(m, a[0] + w * (b[0] - a[0]), (a[1] + w * (b[1] - a[1])) / 2, fix="x")
            ph, tm = np.meshgrid(tau + np.linspace(-0.012, 0.012, 9), np.maximum(coast + np.linspace(-0.25, 0.25, 7), 0.0))
            found = [ot.along_velocity(o, ph.ravel(), tm.ravel(), k, h_km=185.0) for k in (1, -1)]
            best = min(((r["total"][i], r["inclination"][i]) for r in found if len(r["total"]) for i in [int(np.argmin(r["total"]))]),
                       key=lambda q: abs(q[0] - total))
            name = f"{point}, x₀ = {x0:,} km"
            out += [Row(f"{name}: both manoeuvres", total, best[0], "m/s", 1, 1.0), Row(f"{name}: inclination", inc, best[1], "°", 1, 1.0)]
    return out


@check("ueda_flyby", "OrbitTransferPage", "Transfer to the Gateway orbit with a manoeuvre at the Moon",
       "Ueda, Temporal Deep Unrolling-Based Global Search for Earth-Moon L2 NRHO Transfer Trajectories and Identification of New Solution Families, IAC-26-C1.7.1 (2026), Table 6, transfer 7",
       "From a circular orbit at 200 km, inclined 30°, to the near-rectilinear halo orbit with a period of 6.5624 days, with manoeuvres at the closest approach to "
       "the Moon and on arrival. The orbit is computed again from the printed distance below the Moon. Halo minimises the sum for a time of flight of at most 6.049 days; "
       "the cost function of the paper also contains the time of flight, so that the two results need not be equal.")
def _ueda_flyby():
    from . import cr3bp
    from . import orbit_transfer as ot
    from .models import CR3BP
    ge, gm, L = 398600.435507, 4902.800118, 384748.0
    m = CR3BP(mu=gm / (ge + gm), lstar=L, tstar=np.sqrt(L**3 / (ge + gm)))
    x0 = [1 - m.mu + 13090.394 / L, 0.0, -70021.838 / L, 0.0, -0.105411 / m.vstar, 0.0]
    o = cr3bp.correct_symmetric(m, x0, 6.5624 * DAY / m.tstar / 2, fix="z")
    q = min(ot.flyby(o, h_km=200.0, t_max_days=6.0492, h_flyby_km=50.0, inclination=30.0, faster=False), key=lambda q: q.total_ms)
    return [Row("Period of the orbit", 6.5624, o.period * m.tstar / DAY, "days", 4, 1e-4),
            Row("Speed at the apolune", 0.105411, abs(o.x0[4]) * m.vstar, "km/s", 6, 2e-6),
            Row("Departure manoeuvre", 3131.7, q.dv_departure, "m/s", 1, 2.0),
            Row("The two later manoeuvres", 390.19, q.dv_after, "m/s", 2, 3.0),
            Row("Flight time", 6.0492, q.days, "days", 4, 0.3)]


def _first_harmonic(o):
    """Amplitude of the first harmonic of z along the orbit, in the units of the model."""
    from .propagate import propagate_batch
    t = np.arange(1, 2001) / 2000
    z = propagate_batch(o.model, np.tile(o.x0, (len(t), 1)), 0.0, t * o.period).xf[:, 2]
    return float(abs(2.0 * np.mean(z * np.exp(-2j * np.pi * t))))


@check("gomez_manifold", "OrbitTransferPage", "Minimum distance of the manifold of a Sun–Earth halo orbit from the Earth",
       "Gómez, Llibre, Martínez and Simó, Dynamics and Mission Design Near Libration Points, Vol. I, World Scientific (2001), section 3.4.2",
       "Minimum distance of the stable manifold of an L1 halo orbit from the centre of the Earth, with the speed and the inclination at this point. The amplitude "
       "$\\beta$ is the first harmonic of $z$ divided by the distance from L1 to the Earth. The mass of the Moon is added to that of the Earth; the last speed is computed "
       "without it.")
def _gomez_manifold():
    from scipy.optimize import brentq

    from . import cr3bp
    from . import orbit_transfer as ot
    from .models import CR3BP
    m = CR3BP(mu=3.040357143e-6, lstar=1.495978707e8, tstar=365.25636 * DAY / (2 * np.pi), primaries=("SUN", "EARTH"))
    home = ot.Home(m)
    gamma = brentq(lambda q: (1 - m.mu - q) - (1 - m.mu) / (1 - q) ** 2 + m.mu / q**2, 0.005, 0.02)
    fam = cr3bp.halo_family(m, "L1", branch="N", n=60, z_kick=4e-4)
    size = [_first_harmonic(o) / gamma for o in fam]
    out = []
    for beta, d, v, inc, v_earth in ((0.08, 11327.0, 8.3968, 6.3, None), (0.199, 6562.2, 11.057, 15.7, 10.990), (0.2, 6514.0, 11.099, None, None)):
        i = next(i for i in range(len(size) - 1) if (size[i] - beta) * (size[i + 1] - beta) <= 0)
        a, b = fam[i], fam[i + 1]

        def orbit(w):
            return cr3bp.correct_symmetric(m, a.x0 + w * (b.x0 - a.x0), (a.period + w * (b.period - a.period)) / 2, fix="z")
        o = orbit(brentq(lambda w: _first_harmonic(orbit(w)) / gamma - beta, 0.0, 1.0, xtol=1e-6))
        q = min((ot.closest_on_manifold(o, k, eps_km=20.0) for k in (1, -1)), key=lambda q: q["distance"])
        name = f"β = {beta:g}"
        out += [Row(f"{name}: smallest distance", d, q["distance"], "km", 1, 2.0), Row(f"{name}: speed there", v, q["speed"], "km/s", 4, 0.003)]
        if inc:
            out.append(Row(f"{name}: inclination", inc, q["inclination"], "°", 1, 0.1))
        if v_earth:
            out.append(Row(f"{name}: speed without the Moon's mass", v_earth, float(np.sqrt(
                q["speed"] ** 2 - 2 * (home.gm_model - home.gm) / q["distance"])), "km/s", 3, 0.002))
    return out


@check("howell_isee3", "OrbitTransferPage", "Transfer to a Sun–Earth halo orbit with the amplitude of the ISEE-3 orbit",
       "Howell, Barden and Lo, Application of Dynamical Systems Theory to Trajectory Design for a Libration Point Mission, "
       "J. Astronaut. Sci. 45(2), 161–178 (1997), Fig. 3",
       "The insertion manoeuvre into an L1 halo orbit with an amplitude of 120,000 km normal to the ecliptic. Its stable manifold does not reach the altitude of a "
       "parking orbit, so that this manoeuvre is required. Halo computes the transfer with the smallest Δv from a circular orbit at 185 km; the paper does not print the altitude or the flight time.")
def _howell_isee3():
    from . import orbit_transfer as ot
    o = ot.target_orbit("sun-earth", "L1 halo (north)", 120_000.0)
    return [Row("Insertion manoeuvre", 20.8, ot.direct(o, h_km=185.0, t_max_days=260.0)[-1].dv_after, "m/s", 1, 0.3)]


# ------------------------------------------------------------------ staying on an orbit
@check("parker_keeping", "CR3BPPage", "Station-keeping on a halo orbit near the Moon",
       "Parker and Anderson, Low-Energy Lunar Trajectory Design, JPL Deep Space Communications and Navigation Series (2013), Table 6-5",
       "Annual station-keeping cost of a southern L2 halo orbit with an out-of-plane amplitude of 10,000 km. A manoeuvre at each crossing of $y=0$ is computed such that $\\dot{x}$ is zero at the second or "
       "third crossing after it. Errors: 100 m, 1 mm/s and 2 mm/s for the manoeuvre. The book uses a model with the ephemeris positions of the Sun, the Earth and the Moon, "
       "Halo in the circular three-body problem, so a difference of some per cent is expected. The book's row for the first crossing is not compared: "
       "that cost is caused by the eccentricity of the orbit of the Moon, which is not included in the model of Halo. Tab Station-keeping.")
def _parker_keeping():
    from . import orbit_transfer as ot
    from . import station_keeping as sk
    o = ot.target_orbit("earth-moon", "L2 halo (south)", 10_000.0)
    out = []
    for name, ahead, year, burn, spread in (("Second crossing", 1.0, 3.1067, 0.0643, 0.0525), ("Third crossing", 1.5, 3.2276, 0.0667, 0.0522)):
        r = sk.simulate(o, look_ahead=ahead, burns_per_rev=2, position_km=0.1, velocity_cms=0.1, burn_percent=0.0, burn_cms=0.2, days=365.25)
        b = r["burns"][:, r["alive"]]
        out += [Row(f"{name}: cost in a year", year, r["mean"], "m/s", 2, 0.2), Row(f"{name}: average manoeuvre", burn, r["burn_ms"], "m/s", 4, 0.004),
                Row(f"{name}: standard deviation of the manoeuvres", spread, float(b.std()), "m/s", 4, 0.003)]
    return out


# ------------------------------------------------------------------ files from other programs
@check("gmat_flight", "OwnTrajectoryPage", "Lunar flyby trajectory with one manoeuvre, computed by GMAT",
       "NASA GMAT R2026a, script in tools/gmat_compare/make_flight.py, planets from DE421",
       "A trajectory from low Earth orbit past the Moon was propagated with GMAT and written as a CCSDS OEM. The file contains the states immediately before and after the manoeuvre, and their difference is the $\\Delta v$. Both states are omitted here, so that the manoeuvre "
       "lies between two points two minutes apart, and Halo determines its epoch and its components from the neighbouring points. The first state is then propagated with the model of Halo and this manoeuvre. GMAT also provides one state relative to the Moon and one in its axes that rotate with the Earth and the Moon. The velocity of GMAT in these axes does not contain the "
       "slow rotation of the orbital plane of the Moon, $\\omega_x$, and it is therefore compared without this term; with the term, the velocity of Halo is the time derivative of the position.")
def _gmat_flight():
    from . import own_trajectory as own_
    from . import synodic
    own = own_.read(DATA / "example_flight.oem")
    k = int(np.nonzero(np.diff(own.et) == 0.0)[0][0])                   # the state before and the state after the burn, at one time
    own = replace(own, et=np.delete(own.et, [k, k + 1]), x=np.delete(own.x, [k, k + 1], axis=0), starts=[0])
    ref = json.loads((DATA / "checks_gmat_flight.json").read_text(encoding="utf-8"))
    with de421():
        r = own_.intervals(own)
        b = r["burns"][0]
        end = own_.compare(own, burns=r["burns"])[-1]
        moon = synodic.convert_many(ref["earth"], ref["et"], "J2000/EARTH", own_.VIEWS["J2000/MOON"])[0]
        c = synodic.conversion(ref["earth"], ref["et"], "J2000/EARTH", "EM")
    q, v = c.qb[0], c.qb[1] + np.cross([c.b.omega[0], 0.0, 0.0], c.qb[0])
    rows = [Row(f"Manoeuvre, {n} component", p, float(h), "m/s", 4, 1e-3) for n, p, h in zip("xyz", ref["burn_ms"], b.dv)]
    rows += [Row("Epoch of the manoeuvre", ref["t_burn"], b.et - ref["et0"], "s after the start", 2, 0.01),
             Row("Distance from the Earth after nine days", float(np.linalg.norm(own.x[-1, :3])), float(np.linalg.norm(end.x[-1, :3])), "km", 1, 2.0,
                 "the dates in the file are rounded to 1 ms")]
    rows += [Row(f"Relative to the Moon, {n}", p, float(h), "km", 3, 2e-3) for n, p, h in zip("xyz", ref["moon"], moon)]
    rows += [Row(f"Rotating axes, {n}", p, float(h), "km", 3, 2e-3) for n, p, h in zip("xyz", ref["turning"], q)]
    return rows + [Row(f"Rotating axes, {n} component of the velocity", p, float(h), "km/s", 8, 2e-8) for n, p, h in zip("xyz", ref["turning"][3:], v)]


# ------------------------------------------------------------------ models
def _final_states(name):
    """Halo's last state of each flight stored in `name`, against the other program's."""
    from .gmat import force_terms
    from .models import EphemerisNBody
    from .propagate import propagate
    out = []
    for c in json.loads((DATA / name).read_text(encoding="utf-8")):
        x0, G = np.array(c["x0"]), np.array(c["x_end"])
        bodies = tuple(c["bodies"])                                             # without any: the Sun with no mass
        m = EphemerisNBody(center=c["center"], bodies=bodies or ("SUN",), eps=1.0 if bodies else 0.0, et_ref=c["et0"], lstar=float(np.linalg.norm(x0[:3])),
                           span=(-1.0, c["days"] + 1.0), gm=c["gm"] | ({} if bodies else {"SUN": 1.0}), slot=6, **force_terms(c))
        s = propagate(m, m.from_dim(x0), 0.0, float(m.tau(c["et0"] + c["t_end"])), rtol=1e-13, atol=1e-13)
        X = m.to_dim(s.x[-1])
        out.append(Row(f"{c['title']}: final distance", float(np.linalg.norm(G[:3])), float(np.linalg.norm(X[:3])), "km", 6,
                       1e-3 if c["days"] < 50 else 3e-3, f"position {1e3 * np.linalg.norm(X[:3] - G[:3]):.3f} m apart"))
    return out


@contextmanager
def de421():
    """JPL's DE421 in place of DE440 while the block runs. The file holds only the days the comparison with GMAT needs."""
    import spiceypy as sp

    from . import spice
    spice.load_default()
    k = str(DATA / "spk" / "de421_excerpt.bsp")
    sp.furnsh(k)
    try:
        yield
    finally:
        sp.unload(k)


@check("gmat", "ModelFidelityPage", "Trajectories computed by NASA GMAT",
       "General Mission Analysis Tool (GMAT) R2026a, NASA Goddard Space Flight Center: PrinceDormand78, accuracy 1e-13, DE421",
       "The same initial state, bodies, gravitational parameters and ephemeris (DE421) in both programs. The published column is GMAT's distance from "
       "the central body at the end. tools/gmat_compare holds the scripts; tests/test_gmat.py compares the complete trajectories.")
def _gmat():
    with de421():
        return _final_states("checks_gmat.json")


@check("godot", "ModelFidelityPage", "Propagation with the DE440 ephemeris",
       "ESA GODOT 1.20.1, states computed with the same ephemeris file and GM values (tools/godot_compare)",
       "Final position after the same initial state. The published column is GODOT's distance from the central body.")
def _godot():
    return _final_states("checks_godot.json")


@lru_cache(maxsize=1)
def rebound_differences():
    """Distance between Halo and REBOUND in each stored case, and what the number is measured against."""
    from . import steppers as S
    from .models import EphemerisNBody
    from .propagate import propagate
    out = {}
    for name, c in json.loads((DATA / "checks_rebound.json").read_text(encoding="utf-8"))["cases"].items():
        x0, G = np.array(c["x0"]), np.array(c["answer"])
        if c["kind"] == "planets":
            m = EphemerisNBody(center="SUN", bodies=tuple(c["planets"]), et_ref=c["et0"], lstar=C.AU, frame="ECLIPJ2000", span=(-5.0, 366 * c["years"][-1]),
                               seg_days=8.0, ncoef=14, gm={**{b: v["gm"] for b, v in c["planets"].items()}, "SUN": c["gm_sun"]}, slot=6)
            s = propagate(m, m.from_dim(x0), 0.0, float(m.tau(c["et0"] + 365.25 * C.DAY * c["years"][-1])), rtol=1e-13, atol=1e-13)
            X = m.to_dim(s.xf)
        else:
            system = {"hilda": "sun-jupiter", "dro": "earth-moon", "halo": "earth-moon"}.get(name, "")
            p = S.Problem(name, c["gm1"], c.get("gm2", 0.0), 1.0 if system else 0.0, x0, c["period"], system)
            method = {"ias15": S.METHODS["dop853"], "whfast": S.METHODS["wisdom_holman"]}.get(c["kind"]) or S.Method(name, name, c["order"], True, 3, tuple(c["weights"]))
            r = S.run(p, method, c["revolutions"], c.get("steps", 1) * method.evaluations, records=c["revolutions"], tol=1e-13)
            X = r.x[-1]
        out[name] = (float(np.linalg.norm(G[:3])), float(np.linalg.norm(X[:3])), float(np.linalg.norm(X[:3] - G[:3])))
    return out


@check("cassini2", "TransferPage", "Published trajectories of the Cassini2 problem",
       "ESA Advanced Concepts Team, Global Trajectory Optimisation Problems, Cassini2: five of the solutions listed there, "
       "www.esa.int/gsp/ACT/projects/gtop/cassini2",
       "Earth, Venus, Venus, Earth, Jupiter, Saturn, with one deep-space manoeuvre on each leg. Halo computes the cost of each published "
       "trajectory: launch $v_\\infty$, manoeuvres and arrival $v_\\infty$. The planets move as in the published problem and not as in DE440.")
def _cassini2():
    from .gtop import CASSINI2, Cassini2
    p = Cassini2()
    return [Row(who, f, float(p.fitness(p.from_gtop(x))[0]), "km/s", 3, 1e-3) for who, f, x in CASSINI2]


@check("rebound", "IntegratorsPage", "Integrators against REBOUND",
       "REBOUND 5.2.5, Rein and Liu, A&A 537 (2012) A128; WHFast: Rein and Tamayo, MNRAS 452 (2015) 376; IAS15: Rein and Spiegel, MNRAS 446 (2015) 1424",
       "The same initial state and the same steps in both programs. The published column is REBOUND's distance from the central body at the end. With the same method only the rounding differs. "
       "In the last row REBOUND integrates the planets too, while Halo takes them from DE440. tools/rebound_compare holds the scripts.")
def _rebound():
    d = rebound_differences()
    text = {"kepler_2": "Two bodies, leapfrog, 20 revolutions", "kepler_4": "Two bodies, leapfrog of order 4", "kepler_6": "Two bodies, leapfrog of order 6",
            "kepler_8": "Two bodies, leapfrog of order 8", "hilda": "Asteroid 3:2 with Jupiter, Wisdom–Holman, 200 revolutions",
            "dro": "Distant retrograde orbit, 5 revolutions, against IAS15", "halo": "Halo orbit at L2, 1 revolution, against IAS15"}
    rows = [Row(t, d[k][0], d[k][1], "", 10, 1e-8 if k == "hilda" else 1e-10, f"positions {d[k][2]:.0e} apart") for k, t in text.items()]
    G, X, apart = (q / C.AU for q in d["oterma"])
    return rows + [Row("Comet Oterma, 1950 to 1970, past Jupiter at 0.1 au", G, X, "au", 7, 1e-5, f"positions {apart * C.AU:,.0f} km apart")]


@check("jpl_resonant", "PoincarePage", "Resonant orbits of the JPL catalogue",
       "JPL Three-Body Periodic Orbit Catalog, resonant families 2:1 and 3:1, ssd.jpl.nasa.gov/tools/periodic_orbits.html (values read in 2026)",
       r"Only the Jacobi constant and the resonance are given to Halo. It finds the orbits, and the period and the stability index $(|\lambda|+1/|\lambda|)/2$ are compared with the catalogue.")
def _jpl_resonant():
    from .models import CR3BP
    from .poincare import resonant_orbits
    m = CR3BP(mu=0.01215058560962404)
    rows = []
    for p, q, C, T, s in ((2, 1, 3.14997195636094, 6.021622492500535, 1.0), (3, 1, 3.14996422041254, 6.47269919940745, 6.06676136695714),
                          (3, 1, 3.02000132991767, 6.37798971123301, 8.42278930084355), (3, 1, 2.89999996690524, 6.330016940237347, 8.17918846036753)):
        o = min(resonant_orbits(m, C, p, q), key=lambda o: abs(o.orbit.period - T))
        rows += [Row(f"{p}:{q} at C = {C:.4f}: period", T, o.orbit.period, "", 9, 1e-8), Row(f"{p}:{q} at C = {C:.4f}: stability index", s, max(1.0, abs(o.nu)), "", 4, 2e-4)]
    return rows


@check("godot_burn", "BurnSearchPage", "Manoeuvre epoch and Δv of ESA's tutorial",
       "GODOT tutorials 2, Optimisation, Burn epoch and delta-v trade, European Space Agency (ESOC), with GODOT 1.20.1",
       "The same first orbit, target and direction. GODOT computes the manoeuvre with Newton's method and automatic derivatives, Halo from a quadratic equation. The first row is printed in the tutorial; the others "
       "come from running it. At 0.4, 0.5 and 0.9 periods the seven iterations of the tutorial do not reach the target, so that these times are omitted.")
def _godot_burn():
    from .burn_search import Problem
    p = Problem()
    return [Row(f"Manoeuvre after {t} periods", 1e3 * v, 1e3 * float(p.delta_v(t)), "m/s", 6, 1e-4)
            for t, v in ((0.2, -0.10771350052681486), (0.1, -0.1126851094469232), (0.3, -0.1608179292386908), (0.6, 0.1173999886072281), (0.7, 0.1077413706121748), (0.8, 0.1521965327332959))]
