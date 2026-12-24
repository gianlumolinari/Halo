"""GTOP Cassini1 (ESA ACT Global Trajectory Optimisation Problems), as coded
in the legacy pagmo (pagmo1) C++ sources: src/problem/cassini_1.cpp,
src/AstroToolbox/mga.cpp, Pl_Eph_An.cpp, PowSwingByInv.cpp and
Astro_Functions.cpp (github.com/esa/pagmo, branch master).

Earth-Venus-Venus-Earth-Jupiter-Saturn, six variables: launch epoch t0
(MJD2000) and five leg times (days). Objective (km/s): launch v-infinity
(counted in full) + the periapsis Delta-v of each powered swing-by (rp from
the turn angle, PowSwingByInv) + Saturn orbit insertion (rp = 108950 km,
e = 0.98) + linear penalties for swing-by radii below fixed thresholds.
Planet states come from GTOP's analytic mean elements (not DE440), with
GTOP's gravitational parameters; Lambert arcs are single-revolution and
prograde (counter-clockwise about +z), as GTOP's lw rule gives.

This differs from pykep's gym `cassini1` (JPL low-precision ephemerides,
max-turn flyby model, 3 km/s free launch v-infinity), which
tests/test_mga.py uses for the MGA fitness cross-check.
"""
from __future__ import annotations

import numpy as np

from . import _kernels as K

KM_AU = 149597870.66
MU_SUN = 1.32712428e11
MU = {1: 22321.0, 2: 324860.0, 3: 398601.19, 4: 42828.3, 5: 126.7e6, 6: 37.9e6, 7: 5.78e6, 8: 6.8e6}
PENALTY = {2: 6351.8, 3: 6778.1, 4: 6000.0, 5: 600000.0, 6: 70000.0}         # km
PENALTY_COEFF = {2: 0.01, 3: 0.01, 4: 0.01, 5: 0.001, 6: 0.01}
RAD = np.pi / 180.0

CASSINI1_SEQUENCE = (3, 2, 2, 3, 5, 6)
CASSINI1_LB = np.array([-1000.0, 30.0, 100.0, 30.0, 400.0, 1000.0])
CASSINI1_UB = np.array([0.0, 400.0, 470.0, 400.0, 2000.0, 6000.0])


def _elements(T, ip):
    """GTOP mean elements (a [AU], e, i, Omega, omega, M [deg]) at T, Julian
    centuries from 1900 ((mjd2000 + 36525) / 36525), planets 1-8."""
    T2, T3 = T * T, T * T * T
    if ip == 1:
        return (0.38709860 + 0 * T, 0.205614210 + 0.000020460 * T - 0.000000030 * T2,
                7.002880555555555560 + 1.86083333333333333e-3 * T - 1.83333333333333333e-5 * T2,
                4.71459444444444444e+1 + 1.185208333333333330 * T + 1.73888888888888889e-4 * T2,
                2.87537527777777778e+1 + 3.70280555555555556e-1 * T + 1.20833333333333333e-4 * T2,
                1.02279380555555556e2 + (1.49472515288888889e+5 + 6.38888888888888889e-6 * T) * T)
    if ip == 2:
        return (0.72333160 + 0 * T, 0.006820690 - 0.000047740 * T + 0.0000000910 * T2,
                3.393630555555555560 + 1.00583333333333333e-3 * T - 9.72222222222222222e-7 * T2,
                7.57796472222222222e+1 + 8.9985e-1 * T + 4.1e-4 * T2,
                5.43841861111111111e+1 + 5.08186111111111111e-1 * T - 1.38638888888888889e-3 * T2,
                2.12603219444444444e2 + (5.8517803875e+4 + 1.28605555555555556e-3 * T) * T)
    if ip == 3:
        return (1.000000230 + 0 * T, 0.016751040 - 0.000041800 * T - 0.0000001260 * T2, 0 * T, 0 * T,
                1.01220833333333333e+2 + 1.7191750 * T + 4.52777777777777778e-4 * T2
                + 3.33333333333333333e-6 * T3,
                3.58475844444444444e2 + (3.599904975e+4 - 1.50277777777777778e-4 * T
                                         - 3.33333333333333333e-6 * T2) * T)
    if ip == 4:
        return (1.5236883990 + 0 * T, 0.093312900 + 0.0000920640 * T - 0.0000000770 * T2,
                1.850333333333333330 - 6.75e-4 * T + 1.26111111111111111e-5 * T2,
                4.87864416666666667e+1 + 7.70991666666666667e-1 * T - 1.38888888888888889e-6 * T2
                - 5.33333333333333333e-6 * T3,
                2.85431761111111111e+2 + 1.069766666666666670 * T + 1.3125e-4 * T2 + 4.13888888888888889e-6 * T3,
                3.19529425e2 + (1.91398585e+4 + 1.80805555555555556e-4 * T + 1.19444444444444444e-6 * T2) * T)
    if ip == 5:
        return (5.2025610 + 0 * T, 0.048334750 + 0.000164180 * T - 0.00000046760 * T2 - 0.00000000170 * T3,
                1.308736111111111110 - 5.69611111111111111e-3 * T + 3.88888888888888889e-6 * T2,
                9.94433861111111111e+1 + 1.010530 * T + 3.52222222222222222e-4 * T2 - 8.51111111111111111e-6 * T3,
                2.73277541666666667e+2 + 5.99431666666666667e-1 * T + 7.0405e-4 * T2 + 5.07777777777777778e-6 * T3,
                2.25328327777777778e2 + (3.03469202388888889e+3 - 7.21588888888888889e-4 * T
                                         + 1.78444444444444444e-6 * T2) * T)
    if ip == 6:
        return (9.5547470 + 0 * T, 0.055892320 - 0.00034550 * T - 0.0000007280 * T2 + 0.000000000740 * T3,
                2.492519444444444440 - 3.91888888888888889e-3 * T - 1.54888888888888889e-5 * T2
                + 4.44444444444444444e-8 * T3,
                1.12790388888888889e+2 + 8.73195138888888889e-1 * T - 1.52180555555555556e-4 * T2
                - 5.30555555555555556e-6 * T3,
                3.38307772222222222e+2 + 1.085220694444444440 * T + 9.78541666666666667e-4 * T2
                + 9.91666666666666667e-6 * T3,
                1.75466216666666667e2 + (1.22155146777777778e+3 - 5.01819444444444444e-4 * T
                                         - 5.19444444444444444e-6 * T2) * T)
    if ip == 7:
        return (19.218140 + 0 * T, 0.04634440 - 0.000026580 * T + 0.0000000770 * T2,
                7.72463888888888889e-1 + 6.25277777777777778e-4 * T + 3.95e-5 * T2,
                7.34770972222222222e+1 + 4.98667777777777778e-1 * T + 1.31166666666666667e-3 * T2,
                9.80715527777777778e+1 + 9.85765e-1 * T - 1.07447222222222222e-3 * T2 - 6.05555555555555556e-7 * T3,
                7.26488194444444444e1 + (4.28379113055555556e+2 + 7.88444444444444444e-5 * T
                                         + 1.11111111111111111e-9 * T2) * T)
    if ip == 8:
        return (30.109570 + 0 * T, 0.008997040 + 0.0000063300 * T - 0.0000000020 * T2,
                1.779241666666666670 - 9.54361111111111111e-3 * T - 9.11111111111111111e-6 * T2,
                1.30681358333333333e+2 + 1.0989350 * T + 2.49866666666666667e-4 * T2 - 4.71777777777777778e-6 * T3,
                2.76045966666666667e+2 + 3.25639444444444444e-1 * T + 1.4095e-4 * T2 + 4.11333333333333333e-6 * T3,
                3.77306694444444444e1 + (2.18461339722222222e+2 - 7.03333333333333333e-5 * T) * T)
    raise ValueError("GTOP analytic ephemerides: planets 1-8")


def planet_state(mjd2000, ip):
    """Heliocentric state (km, km/s) of planet ip (1 Mercury ... 8 Neptune)
    from GTOP's Planet_Ephemerides_Analytical; mjd2000 may be an array.
    Returns (n, 6)."""
    t = np.atleast_1d(np.asarray(mjd2000, float))
    T = (t + 36525.0) / 36525.0
    a, e, inc, Om, om, M = _elements(T, ip)
    a = a * KM_AU
    inc, Om, om = inc * RAD, Om * RAD, om * RAD
    M = np.fmod(M * RAD, 2 * np.pi)
    E = M + e * np.cos(M)                                   # Mean2Eccentric: Newton, tol 1e-13
    for _ in range(100):
        dE = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E = E - dE
        if np.all(np.abs(dE) < 1e-13):
            break
    b = a * np.sqrt(1 - e * e)
    n = np.sqrt(MU_SUN / a**3)
    xp, yp = a * (np.cos(E) - e), b * np.sin(E)
    den = 1 - e * np.cos(E)
    vxp, vyp = -a * n * np.sin(E) / den, b * n * np.cos(E) / den
    cO, sO, co, so, ci, si = np.cos(Om), np.sin(Om), np.cos(om), np.sin(om), np.cos(inc), np.sin(inc)
    R = np.array([[cO * co - sO * so * ci, -cO * so - sO * co * ci],
                  [sO * co + cO * so * ci, -sO * so + cO * co * ci],
                  [so * si, co * si]])                     # (3, 2, n)
    r = np.einsum("ijn,jn->ni", R, np.array([xp, yp]))
    v = np.einsum("ijn,jn->ni", R, np.array([vxp, vyp]))
    return np.hstack([r, v])


def pow_swingby_inv(vin, vout, alpha):
    """PowSwingByInv: periapsis radius (normalised by the planet's mu) that
    gives the turn angle alpha for hyperbolae of excess speeds vin and vout,
    and the periapsis Delta-v |sqrt(vout^2 + 2/rp) - sqrt(vin^2 + 2/rp)|.
    Newton from rp = 1, 30 iterations at most, tolerance 1e-8, halving rp
    when a step would make it negative (as GTOP). Arrays allowed."""
    aIN, aOUT = 1.0 / vin**2, 1.0 / vout**2
    rp = np.ones_like(aIN)
    err = np.ones_like(aIN)
    for _ in range(30):
        act = err > 1e-8
        if not act.any():
            break
        f = np.arcsin(aIN / (aIN + rp)) + np.arcsin(aOUT / (aOUT + rp)) - alpha
        df = (-aIN / np.sqrt((rp + 2 * aIN) * rp) / (aIN + rp)
              - aOUT / np.sqrt((rp + 2 * aOUT) * rp) / (aOUT + rp))
        new = rp - f / df
        pos = new > 0
        err = np.where(act & pos, np.abs(new - rp), err)
        rp = np.where(act, np.where(pos, new, rp / 2), rp)
    dv = np.abs(np.sqrt(vout**2 + 2 / rp) - np.sqrt(vin**2 + 2 / rp))
    return dv, rp


class Cassini1:
    """GTOP Cassini1 (single objective); `fitness(X)` on (npop, 6) arrays,
    `bounds()` for halo.optimise. `details(x)` returns the Delta-v terms."""
    sequence = CASSINI1_SEQUENCE
    rp_target = 108950.0
    e_target = 0.98

    def bounds(self):
        return CASSINI1_LB.copy(), CASSINI1_UB.copy()

    def _terms(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        npop, seq = X.shape[0], self.sequence
        epochs = np.cumsum(X, axis=1)                       # planet i at t0 + T1 + ... + Ti
        S = [planet_state(epochs[:, i], p) for i, p in enumerate(seq)]
        V1, V2 = [], []
        w = np.zeros(npop)
        for i in range(len(seq) - 1):
            v1, v2, isol, _ = K.md_lambert_batch(
                np.asfortranarray(S[i][:, :3].T), np.asfortranarray(S[i][:, 3:].T),
                np.asfortranarray(S[i + 1][:, :3].T), np.asfortranarray(S[i + 1][:, 3:].T),
                X[:, i + 1] * 86400.0, MU_SUN, 0, 1.0, 0.0)
            bad = isol <= 0
            V1.append(np.where(bad[:, None], np.nan, v1.T))
            V2.append(np.where(bad[:, None], np.nan, v2.T))
        dv_launch = np.linalg.norm(V1[0] - S[0][:, 3:], axis=1)
        dv_fb, rps, pen = [], [], np.zeros(npop)
        for i in range(1, len(seq) - 1):
            a, b = V2[i - 1] - S[i][:, 3:], V1[i] - S[i][:, 3:]
            vin, vout = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            alpha = np.arccos(np.clip(np.sum(a * b, axis=1) / (vin * vout), -1.0, 1.0))
            dv, rp = pow_swingby_inv(vin, vout, alpha)
            rp = rp * MU[seq[i]]
            dv_fb.append(dv)
            rps.append(rp)
            thr, c = PENALTY.get(seq[i], 0.0), PENALTY_COEFF.get(seq[i], 0.0)
            pen = pen + np.where(rp < thr, c * np.abs(rp - thr), 0.0)
        mu = MU[seq[-1]]
        vrel = np.linalg.norm(S[-1][:, 3:] - V2[-1], axis=1)
        dv_arr = np.abs(np.sqrt(vrel**2 + 2 * mu / self.rp_target)
                        - np.sqrt(2 * mu / self.rp_target - mu / self.rp_target * (1 - self.e_target)))
        total = np.sum(dv_fb, axis=0) + dv_arr + pen + dv_launch + w
        return dict(total=total, launch=dv_launch, flyby=np.array(dv_fb).T, arrival=dv_arr,
                    penalty=pen, rp=np.array(rps).T)

    def fitness(self, X):
        f = self._terms(X)["total"]
        return np.where(np.isfinite(f), f, 1e3)

    def details(self, x):
        d = self._terms(np.asarray(x, float)[None, :])
        return {k: v[0] for k, v in d.items()}


def cassini1():
    return Cassini1()


# ------------------------------------------------ Cassini2: a deep-space manoeuvre on every leg
CASSINI2 = (                                                  # author, km/s, published vector
    ("Vinkó and Izzo, March 2008", 8.924,
     [-815.144, 3, 0.623166, 0.444834, 197.334, 425.171, 56.8856, 578.523, 2067.98, 0.01, 0.470415, 0.01, 0.0892135, 0.9, 1.05044, 1.38089, 1.18824,
      76.5066, -1.57225, -2.01799, -1.52153, -1.5169]),
    ("Addis, Cassioli, Locatelli and Schoen, May 2008", 8.53,
     [-775.073192377, 3.34939840763, 0.519859871615, 0.377648835192, 164.514496917, 420.857826262, 54.7953357438, 587.550012334, 2172.83783929,
      0.666969680984, 0.437098773474, 0.0143681690338, 0.0151496118993, 0.0852702838402, 1.54714942102, 1.18980793974, 1.25955058062, 71.3030467945,
      -1.62797088705, -1.98297404025, -1.53976626419, -1.51425029677]),
    ("Vasile, Minisci and Locatelli, July 2008", 8.409,
     [-779.060197373242, 3.32046443745595, 0.531333503613675, 0.376218447342955, 168.685775870437, 422.672656805198, 53.3360098337041,
      589.777827855018, 2200, 0.718720247401635, 0.532962541494841, 0.159170896444411, 0.470495109020601, 0.0986526263521857, 1.46946051297954,
      1.05138706406598, 1.30594027188689, 69.8194077461197, -1.60160853231321, -1.9600386515463, -1.55445003054861, -1.51343200828766]),
    ("Addis, Cassioli, Locatelli and Schoen, September 2008", 8.405,
     [-778.765203484, 3.23018448427, 0.523118701494, 0.392764786131, 165.698711849, 424.757237926, 53.7855982056, 589.617865592, 2197.32875485,
      0.733366262496, 0.545182500335, 0.02342601953, 0.07119604834, 0.0508270625102, 1.31540232722, 1.09024682281, 1.29246247343, 70.037231829,
      -1.58673415524, -1.96631114594, -1.54982899287, -1.51341338598]),
    ("Vasile, Minisci and Locatelli, July 2008, second solution", 8.385,
     [-779.046753814506, 3.25911446832345, 0.525976214695235, 0.38086496458657, 167.378952534645, 424.028254165204, 53.2897409769205,
      589.766954923325, 2200, 0.769483451363201, 0.513289529822621, 0.0274175362264024, 0.263985256705873, 0.599984695281461, 1.34877968657176, 1.05,
      1.30730278372017, 69.8090142993495, -1.5937371121191, -1.95952512232447, -1.55498859283059, -1.5134625299674]),
)


class Cassini2:
    """GTOP Cassini2: Earth-Venus-Venus-Earth-Jupiter-Saturn with unpowered flybys and one deep-space manoeuvre per leg, 22
    variables. Objective (km/s): launch v_inf + manoeuvres + v_inf at Saturn. Bounds and solutions from
    https://www.esa.int/gsp/ACT/projects/gtop/cassini2/. The calculation is `halo.mga.MGAProblem` with the planet positions,
    gravitational parameters and radii of GTOP; `from_gtop` changes the order and axes of a published vector to Halo's."""
    sequence = CASSINI1_SEQUENCE
    names = {2: "VENUS", 3: "EARTH", 5: "JUPITER", 6: "SATURN"}
    radius = {2: 6052.0, 3: 6378.0, 5: 71492.0, 6: 60330.0}
    rp = ((1.05, 6.0), (1.05, 6.0), (1.15, 6.5), (1.7, 291.0))

    def __init__(self):
        from .mga import Body, MGAProblem
        number = {n: i for i, n in self.names.items()}
        self.problem = MGAProblem(
            [self.names[i] for i in self.sequence], (-1000.0, 0.0), [(100.0, 400.0), (100.0, 500.0), (30.0, 300.0), (400.0, 1600.0), (800.0, 2200.0)],
            encoding="mga-1dsm", vinf=(3.0, 5.0), eta=(0.01, 0.9), add_vinf_dep=True, arrival="rendezvous", mu_sun=MU_SUN,
            ephemeris=lambda body, et: planet_state(np.atleast_1d(et) / 86400.0 + 0.5, number[body]),
            bodies=[Body(self.names[i], MU[i], self.radius[i], self.radius[i]) for i in self.sequence])

    def bounds(self):
        lb, ub = self.problem.bounds()
        lb[6::4], ub[6::4] = -np.pi, np.pi
        lb[7::4], ub[7::4] = np.array(self.rp).T
        return lb, ub

    def fitness(self, X):
        return self.problem.fitness(X)

    def from_gtop(self, x):
        """[t0, v_inf, u, v, T1..T5, eta1..eta5, rp1..rp4, b1..b4], v_inf in the axes of the Earth's motion -> Halo's vector."""
        x = np.asarray(x, float)
        th, ph = 2.0 * np.pi * x[2], np.arccos(2.0 * x[3] - 1.0) - np.pi / 2.0
        s = planet_state(np.array([x[0]]), 3)[0]
        i = s[3:] / np.linalg.norm(s[3:])
        k = np.cross(s[:3], s[3:]) / np.linalg.norm(np.cross(s[:3], s[3:]))
        d = np.cos(ph) * np.cos(th) * i + np.cos(ph) * np.sin(th) * np.cross(k, i) + np.sin(ph) * k
        out = [x[0], np.arctan2(d[1], d[0]) / (2.0 * np.pi) % 1.0, (np.cos(np.arcsin(d[2]) + np.pi / 2.0) + 1.0) / 2.0, x[1], x[9], x[4]]
        for n in range(4):
            out += [x[18 + n], x[14 + n], x[10 + n], x[5 + n]]
        return np.array(out)


# ------------------------------------------------ edge-parameterised search
# The published Cassini1 optimum sits 0.005 d below the time of flight at which
# the Venus-Venus leg's prograde transfer angle reaches 360 deg: there the
# single-revolution Lambert arc flips to the short way and the cost jumps
# (4.93 -> >120 km/s), while it falls steeply toward the edge. That basin is
# ~3e-4 of the box wide in T2, so DE-type searches settle at 5.3034 km/s.
# Measuring a leg's time of flight from its 360-deg edge, T = T_edge - delta
# with log10(delta) searched, makes the cliff a bound. Doing this for every
# leg in turn and keeping the best uses no knowledge of the answer.
def _prograde_angle(r1, r2):
    return np.mod(np.arctan2(r2[:, 1], r2[:, 0]) - np.arctan2(r1[:, 1], r1[:, 0]), 2 * np.pi)


def transfer_angle_edge(t_start, leg, lo, hi, w=0.0, sequence=CASSINI1_SEQUENCE, n=80):
    """Times of flight in [lo, hi] at which leg `leg`'s prograde transfer
    angle (ecliptic longitudes of the departure and arrival planets) wraps
    through 360 deg, per row of t_start; w in [0, 1) picks among the wraps in
    the interval (floor(w * count)). NaN where there is none. Bracketed on an
    n-point grid, then bisected to 1e-9 d."""
    t_start = np.atleast_1d(np.asarray(t_start, float))
    pa, pb = sequence[leg], sequence[leg + 1]
    r1 = planet_state(t_start, pa)[:, :3]
    T = np.linspace(lo, hi, n)
    th = np.array([_prograde_angle(r1, planet_state(t_start + Tk, pb)[:, :3]) for Tk in T]).T
    wrap = th[:, 1:] < th[:, :-1] - np.pi
    cnt = wrap.sum(1)
    want = np.floor(np.broadcast_to(np.asarray(w, float), cnt.shape) * np.maximum(cnt, 1)).astype(int) + 1
    hit = wrap & (np.cumsum(wrap, 1) == want[:, None])
    k = np.where(hit.any(1), hit.argmax(1), -1)
    a = np.where(k >= 0, T[np.maximum(k, 0)], np.nan)
    b = a + (T[1] - T[0])
    for _ in range(40):
        c = 0.5 * (a + b)
        tc = _prograde_angle(r1, planet_state(t_start + np.nan_to_num(c), pb)[:, :3])
        ta = _prograde_angle(r1, planet_state(t_start + np.nan_to_num(a), pb)[:, :3])
        left = tc > ta - 1e-12                       # still before the wrap
        a, b = np.where(left, c, a), np.where(left, b, c)
    return a


class EdgeLeg:
    """Cassini1 with leg `leg`'s time of flight measured from its 360-deg
    edge: variables (t0, T1, .., log10 delta in place of T_leg, .., T5, w), w
    choosing the wrap. `to_x(z)` maps back to the GTOP variables."""

    def __init__(self, problem, leg):
        self.p, self.leg = problem, leg
        self.lb0, self.ub0 = problem.bounds()

    def bounds(self):
        lb, ub = np.r_[self.lb0, 0.0], np.r_[self.ub0, 0.999]
        lb[self.leg + 1], ub[self.leg + 1] = -4.0, 1.5
        return lb, ub

    def to_x(self, Z):
        Z = np.atleast_2d(np.asarray(Z, float))
        X = Z[:, :6].copy()
        i = self.leg + 1
        t_start = Z[:, 0] + Z[:, 1:i].sum(1)
        e = transfer_angle_edge(t_start, self.leg, self.lb0[i], self.ub0[i], Z[:, 6], self.p.sequence)
        X[:, i] = e - 10.0 ** Z[:, i]
        return X

    def fitness(self, Z):
        X = self.to_x(Z)
        i = self.leg + 1
        bad = ~np.isfinite(X[:, i]) | (X[:, i] < self.lb0[i])
        f = self.p.fitness(np.where(bad[:, None], self.lb0, X))
        return np.where(bad, 1e3, f)


def _edge_job(args):
    from .optimise import jde
    leg, seed, pop, gens = args
    p = cassini1()
    if leg is None:
        lb, ub = p.bounds()
        r = jde(p.fitness, lb, ub, pop=pop, gens=gens, seed=seed)
        return leg, seed, float(r.f), r.x
    E = EdgeLeg(p, leg)
    lb, ub = E.bounds()
    r = jde(E.fitness, lb, ub, pop=pop, gens=gens, seed=seed)
    return leg, seed, float(r.f), E.to_x(r.x)[0]


def edge_search(legs=None, seeds=(0, 1), pop=70, gens=3000, workers=None, progress=print):
    """Global search on Cassini1: jDE on the plain variables and on each leg's
    edge parameterisation (legs: default all), seeds per case; returns the best
    point in GTOP variables, its value and every run's result."""
    from concurrent.futures import ProcessPoolExecutor
    p = cassini1()
    cases = [None] + list(range(len(p.sequence) - 1)) if legs is None else list(legs)
    jobs = [(leg, s, pop, gens) for leg in cases for s in seeds]
    runs = []
    if workers == 1:
        out = map(_edge_job, jobs)
    else:
        ex = ProcessPoolExecutor(workers)
        out = ex.map(_edge_job, jobs)
    for leg, seed, f, x in out:
        runs.append(dict(leg=leg, seed=seed, f=f, x=np.asarray(x)))
        progress(f"{'plain' if leg is None else f'edge of leg {leg}'} seed {seed}: {f:.6f} km/s")
    if workers != 1:
        ex.shutdown()
    best = min(runs, key=lambda r: r["f"])
    return dict(x=best["x"], f=float(p.fitness(best["x"][None])[0]), leg=best["leg"], runs=runs)
