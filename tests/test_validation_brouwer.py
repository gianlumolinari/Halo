"""Validation of the first-order Brouwer-Lyddane mean/osculating mapping in
`halo.elements` (roadmap B27).

1. Round trip mean -> osculating -> mean: the two first-order maps differ from
   exact inverses by terms of order J2^2.
2. Secular rates: a mean state is mapped to osculating, propagated numerically
   under J2 (SciPy DOP853, acceleration written here), mapped back to mean
   elements along the arc; the mean a, e, i stay constant and the mean angles
   drift at the first-order secular rates.

Secular rates (Brouwer 1959; Vallado, "Fundamentals of Astrodynamics and
Applications", sec. 9.6.1). Derivation: the J2 potential averaged over the mean
anomaly is
    R_avg = (n^2 J2 Re^2 / (4 eta^3)) (3 cos^2 i - 1),   eta = sqrt(1 - e^2),
and Lagrange's planetary equations with R_avg (which depends on a, e, i only) give
    dOmega/dt = (1/(n a^2 eta sin i)) dR/di                  = -(3/2) n J2 (Re/p)^2 cos i
    domega/dt = (eta/(n a^2 e)) dR/de - (cot i/(n a^2 eta)) dR/di
                                                             = (3/4) n J2 (Re/p)^2 (5 cos^2 i - 1)
    dM/dt     = n - (2/(n a)) dR/da - (eta^2/(n a^2 e)) dR/de
                                                             = n [1 + (3/4) J2 (Re/p)^2 eta (3 cos^2 i - 1)]
with p = a eta^2 and da/dt = de/dt = di/dt = 0.

The mapping is singular at the critical inclination (1 - 5 cos^2 i = 0) and
loses accuracy near it; that neighbourhood is not covered here.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import elements
from halo.orbit import mean_to_true, true_to_mean

MU = 398600.4418
J2 = 1.08262668e-3
RE = 6378.1363

# a [km], e, i, raan, argp, M [rad]
_CASES = {
    "leo": [7000.0, 0.01, 0.9, 1.0, 2.0, 0.5],
    "leo_e0.1": [8000.0, 0.1, 0.5, 3.0, 1.0, 4.0],
    "heo_e0.7": [26560.0, 0.7, 1.1, 0.3, 4.7, 2.0],
    "retrograde": [7200.0, 0.05, 1.7, 2.0, 1.0, 3.0],
}


def _wrap(x):
    return (np.asarray(x) + math.pi) % (2.0 * math.pi) - math.pi


def _round_trip_error(coe, j2):
    """[da/a, de, di, dOmega, d(Omega + omega + M)]: the set that stays well
    defined at small e (omega and M separately are amplified by 1/e)."""
    osc = elements.brouwer_mean_to_osculating(coe, j2=j2, r_eq=RE)
    back = np.asarray(elements.osculating_to_brouwer_mean(osc, j2=j2, r_eq=RE))
    d = back - np.asarray(coe)
    return np.array([d[0] / coe[0], d[1], d[2], float(_wrap(d[3])), float(_wrap(d[3] + d[4] + d[5]))])


@pytest.mark.parametrize("name", list(_CASES))
def test_round_trip_error_is_second_order_in_j2(name):
    """The osculating - mean differences are of order J2 (up to 2 km in a,
    1e-3 in the angles); the round trip must return the input to order J2^2.

    Tolerances
      ratio of the error norm for 2 J2 against J2: 4 +- 0.5 (the next term, of
      order J2^3, changes the ratio by about J2 times a coefficient).
      size: norm < 100 J2^2 = 1.2e-4. The coefficient is the square of the
      first-order one, which is up to ~7 in units of J2 for these orbits
      (first-order angle terms of 7e-3 rad against J2 = 1.1e-3). Measured
      0.5 to 1.1 J2^2 for the low orbits and 26 J2^2 for e = 0.7.
    """
    coe = _CASES[name]
    e1 = np.linalg.norm(_round_trip_error(coe, J2))
    e2 = np.linalg.norm(_round_trip_error(coe, 2.0 * J2))
    first_order = np.asarray(elements.brouwer_mean_to_osculating(coe, j2=J2, r_eq=RE)) - np.asarray(coe)
    assert abs(first_order[0]) > 0.1                      # the map does something (km)
    assert 3.5 < e2 / e1 < 4.5
    assert e1 < 100.0 * J2**2


def _j2_rhs(_t, y):
    """Point mass plus J2: gradient of U = (mu/r)(1 - J2 (Re/r)^2 (3 z^2/r^2 - 1)/2):
        a = -mu r/r^3 - (3/2) J2 mu Re^2 / r^5 [x (1 - 5 z^2/r^2), y (1 - 5 z^2/r^2), z (3 - 5 z^2/r^2)]."""
    r, v = y[:3], y[3:]
    d = np.linalg.norm(r)
    z2 = (r[2] / d) ** 2
    k = 1.5 * J2 * MU * RE**2 / d**5
    acc = -MU * r / d**3 - k * np.array([r[0] * (1.0 - 5.0 * z2), r[1] * (1.0 - 5.0 * z2), r[2] * (3.0 - 5.0 * z2)])
    return np.r_[v, acc]


@pytest.mark.parametrize("name,days", [("leo", 2.0), ("leo_e0.1", 2.0), ("heo_e0.7", 4.0), ("retrograde", 2.0)])
def test_mean_elements_under_j2_follow_first_order_secular_rates(name, days):
    """Tolerances
      rates: |fitted - analytic| < 10 J2 x n J2 (Re/p)^2, i.e. second order: the
      first-order theory leaves secular terms of order J2^2 n (measured up to
      5 J2 in that unit).
      mean a: peak-to-peak below 10 J2 times the peak-to-peak of the osculating
      a (the short-period oscillation is removed to first order; what is left
      is of relative order J2). Mean e and i: peak-to-peak below 100 J2^2, as
      for the round trip.
    """
    a, e, inc, _, _, _ = coe = _CASES[name]
    osc0 = elements.brouwer_mean_to_osculating(coe, j2=J2, r_eq=RE)
    nu0 = float(mean_to_true(osc0[5], osc0[1]))
    rv0 = elements.coe_to_rv([osc0[0], osc0[1], osc0[2], osc0[3], osc0[4], nu0], MU)
    t = np.linspace(0.0, days * 86400.0, 400)
    sol = solve_ivp(_j2_rhs, (0.0, t[-1]), rv0, t_eval=t, method="DOP853", rtol=1e-12, atol=1e-9)

    mean, a_osc = [], []
    for k in range(t.size):
        c = elements.rv_to_coe(sol.y[:, k], MU)
        a_osc.append(c[0])
        m_osc = float(true_to_mean(c[5], c[1]))
        mean.append(elements.osculating_to_brouwer_mean([c[0], c[1], c[2], c[3], c[4], m_osc], j2=J2, r_eq=RE))
    mean = np.array(mean)

    n = math.sqrt(MU / a**3)
    eta = math.sqrt(1.0 - e * e)
    k2 = J2 * (RE / (a * eta * eta)) ** 2
    ci = math.cos(inc)
    rates = {
        3: -1.5 * n * k2 * ci,
        4: 0.75 * n * k2 * (5.0 * ci * ci - 1.0),
        5: n * (1.0 + 0.75 * k2 * eta * (3.0 * ci * ci - 1.0)),
    }
    for idx, rate in rates.items():
        fitted = np.polyfit(t, np.unwrap(mean[:, idx]), 1)[0]
        assert abs(fitted - rate) < 10.0 * J2 * n * k2

    assert np.ptp(mean[:, 0]) < 10.0 * J2 * np.ptp(a_osc)
    assert np.ptp(mean[:, 1]) < 100.0 * J2**2
    assert np.ptp(mean[:, 2]) < 100.0 * J2**2


@pytest.mark.parametrize("coe", [[12000.0, 0.3, 1.4, 1.0, 2.0, 0.5], [8000.0, 0.1, 0.5, 1.0, 2.0, 0.5]])
def test_mean_longitude_has_no_first_order_oscillation(coe):
    """M + omega + Omega of the mean elements grows linearly up to terms of order J2^2. The short-period terms of l and g on
    p. 395 of Brouwer (1959) have different factors, and their sum is missing in Schaub and Junkins, Eq. G.306: without it
    the oscillation is 0.15 J2 for the first orbit. With it, 2 J2^2 or less."""
    osc = elements.brouwer_mean_to_osculating(coe, j2=J2, r_eq=RE)
    rv0 = elements.coe_to_rv([*osc[:5], float(mean_to_true(osc[5], osc[1]))], MU)
    t = np.linspace(0.0, 3 * 2 * math.pi * math.sqrt(coe[0]**3 / MU), 181)
    sol = solve_ivp(_j2_rhs, (0.0, t[-1]), rv0, t_eval=t, method="DOP853", rtol=1e-12, atol=1e-9)
    lon = []
    for y in sol.y.T:
        c = elements.rv_to_coe(y, MU)
        lon.append(sum(elements.osculating_to_brouwer_mean([*c[:5], float(true_to_mean(c[5], c[1]))], j2=J2, r_eq=RE)[3:]))
    lon = np.unwrap(lon)
    assert np.ptp(lon - np.polyval(np.polyfit(t, lon, 1), t)) < 3.0 * J2**2
