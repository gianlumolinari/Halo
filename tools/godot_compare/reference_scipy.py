"""Independent reference for the GEO cases: SciPy DOP853 on the Earth-centred
equations, with Moon and Sun positions from SPICE (cubic-spline interpolated
on a 1-hour grid), J2 about the ICRF z axis, and optionally the "figure"
term: the acceleration of the Earth's centre caused by the third bodies
acting on the Earth's J2 field, a_E = −Σ_b (GM_b / GM_E) a_J2(r_b) (Newton's
third law), which enters the spacecraft's relative acceleration as −a_E.

Used to explain the halo–GODOT difference of the geo_full case.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline


def a_j2(r, gm, j2, R):
    x, y, z = r
    r2 = x * x + y * y + z * z
    rn = np.sqrt(r2)
    k = -1.5 * j2 * gm * R * R / rn**5
    f = 5 * z * z / r2
    return k * np.array([x * (1 - f), y * (1 - f), z * (3 - f)])


def propagate(case, figure_term=False, rtol=1e-12):
    from halo import spice
    spice.load_default()
    et0, days = float(case["et0"]), float(case["days"])
    grid = et0 + np.arange(-3600.0, days * 86400.0 + 7200.0, 3600.0)
    pos = {b: CubicSpline(grid - et0, np.atleast_2d(spice.position(b, grid, case["center"], "J2000")))
           for b in case["bodies"]}
    gm = {k: float(v) for k, v in case["gm"].items()}
    gmc = gm[case["center"]]
    j2 = case.get("j2")

    def rhs(t, y):
        r = y[:3]
        a = -gmc * r / np.linalg.norm(r) ** 3
        if j2:
            a += a_j2(r, gmc, j2["value"], j2["radius"])
        for b in case["bodies"]:
            rb = pos[b](t)
            d = rb - r
            a += gm[b] * (d / np.linalg.norm(d) ** 3 - rb / np.linalg.norm(rb) ** 3)
            if figure_term and j2:
                a += (gm[b] / gmc) * a_j2(rb, gmc, j2["value"], j2["radius"])     # −a_E
        return np.r_[y[3:], a]

    t = np.arange(0.0, days * 86400.0 + 0.5, case["step"])
    s = solve_ivp(rhs, (0.0, t[-1]), np.asarray(case["x0"], float), method="DOP853", t_eval=t, rtol=rtol,
                  atol=rtol * 1e-3)
    return t, s.y.T
