"""The computation of the station-keeping cost of an orbit: every step in symbols, then with the numbers of the first simulated manoeuvre."""
from __future__ import annotations

import numpy as np

from .frames_text import Text, dot, number, numbers, power

SOURCES = ("Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), sections 6.6.2.4 and 6.6.2.5. Muralidharan, Stretching Directions in Cislunar Space: "
           "Stationkeeping and an Application to Transfer Trajectory Design, PhD thesis, Purdue University (2021), sections 4.6, 5.1 and 5.4.")


def _revs(h):
    return f"{h:g} revolution{'' if h == 1 else 's'}"


def station_html(r, theme="dark"):
    """`r` is the result of halo.station_keeping.simulate."""
    T = Text(theme)
    o, m, e, f = r["orbit"], r["orbit"].model, r["errors"], r["first"]
    day, ms = m.tstar / 86400.0, m.vstar * 1e3
    T.title("Station-keeping cost of the orbit")
    T.head("Purpose", False)
    T.par("The position and the velocity of a spacecraft are known only with the errors of the orbit determination, and every manoeuvre has an execution error. According to the largest Floquet multiplier of this orbit, a deviation is multiplied by up to "
          rf"{number(abs(np.abs(o.eig()[0]).max()), 1)} in one revolution of {number(o.period * day, 2)} days. Repeated small manoeuvres are therefore required to remain in the vicinity of the orbit. This page estimates the sum of their magnitudes in one year, the annual station-keeping cost, "
          "by a Monte Carlo simulation (<code>halo.station_keeping.simulate</code>).")
    T.head("Target of a manoeuvre")
    k = r["burns_per_rev"]
    T.par(r"The orbit is symmetric with respect to the $xz$ plane of the rotating frame and crosses this plane perpendicularly, so that $\dot{x}=0$ and $\dot{z}=0$ at $y=0$. The $x$-axis crossing control uses this property (Muralidharan 2021, Sect. 5.1). A trajectory that deviates from the orbit in general "
          rf"crosses the plane with $\dot{{x}}\neq0$. Each manoeuvre is computed such that $\dot{{x}}$ is zero at one future crossing, here "
          rf"{_revs(r['look_ahead'])} ahead. The time to this crossing is called the target horizon. There {'is one manoeuvre' if k == 1 else f'are {k} manoeuvres'} per revolution, and the first is located where the orbit crosses the plane at the larger distance from the smaller primary.")
    T.par("The position and the time of the crossing are not prescribed. An additional condition would restrict the set of admissible manoeuvres, so that the smallest manoeuvre could only become larger or remain the same.")
    q = f["trace"][0] if f["trace"] else None
    T.head("Effect of a manoeuvre on the crossing")
    T.par(r"Let the trajectory cross the plane at the time $t_c$ after the manoeuvre, and let $\Phi(t_c)$ be its state transition matrix. An impulsive manoeuvre $\Delta\mathbf{v}$ changes the state at $t_c$ by the product of the columns 4 to 6 of $\Phi(t_c)$ with $\Delta\mathbf{v}$, and it changes the time of the crossing by "
          r"$\delta t$. To first order (Parker and Anderson 2013, Eq. 6.1),")
    T.eq(r"\delta y=\Phi_{2v}\,\Delta\mathbf{v}+\dot{y}\,\delta t=0\,,\qquad\delta\dot{x}=\Phi_{4v}\,\Delta\mathbf{v}+\ddot{x}\,\delta t")
    T.par(r"where $\Phi_{2v}$ and $\Phi_{4v}$ are the last three elements of the rows 2 and 4 of $\Phi(t_c)$, and $\dot{y}$ and $\ddot{x}$ are evaluated at the crossing. The first equation gives $\delta t=-\Phi_{2v}\,\Delta\mathbf{v}/\dot{y}$ (Eq. 6.2 there). Substituting it into the second equation yields (Eq. 6.3 there)")
    T.eq(r"\delta\dot{x}=\mathbf{a}\cdot\Delta\mathbf{v}\,,\qquad\mathbf{a}=\Phi_{4v}-\frac{\ddot{x}}{\dot{y}}\,\Phi_{2v}")
    T.head("Manoeuvre of minimum magnitude", False)
    T.par(r"The condition $\mathbf{a}\cdot\Delta\mathbf{v}=-\dot{x}$ is a single equation for the three components of $\Delta\mathbf{v}$. A component of $\Delta\mathbf{v}$ perpendicular to $\mathbf{a}$ has no effect on $\dot{x}$ at the crossing to first order and increases the magnitude. "
          r"The manoeuvre of minimum magnitude is therefore parallel to $\mathbf{a}$, $\Delta\mathbf{v}=c\,\mathbf{a}$, and")
    T.eq(r"c\;\mathbf{a}\cdot\mathbf{a}=-\dot{x}\qquad\Rightarrow\qquad\Delta\mathbf{v}=-\frac{\dot{x}}{\mathbf{a}\cdot\mathbf{a}}\,\mathbf{a}")
    T.par("This is the least-squares solution of Parker and Anderson (2013, Eqs. 6.4 and 6.5). Because the equations of motion are nonlinear, the step is repeated with the corrected trajectory until "
          r"$|\dot{x}|$ at the crossing is below 1 mm/s (<code>halo.station_keeping.aim</code>).")
    if q is not None:
        T.head("Numerical values of the first manoeuvre")
        est = f["known"] - f["true"]
        T.par("In the first trial the initial state deviates from the orbit by a random error" + (", and the orbit determination provides a state with the error" if r["estimated"] else ". The manoeuvre is computed from the true state."))
        if r["estimated"]:
            d, w = est[:3] * m.lstar, est[3:] * ms * 100.0
            T.eq(rf"\delta\mathbf{{r}}={numbers(d, 3)}\ \mathrm{{km}}\,,\qquad\delta\mathbf{{v}}={numbers(w, 3)}\ \mathrm{{cm/s}}")
        T.par(rf"This state is propagated to the crossing, which is reached after $t_c={number(q['time'], 5)}$ nondimensional units of time, or {number(q['time'] * day, 3)} days. At the crossing, in nondimensional units "
              rf"with a unit of velocity of {number(ms, 2)} m/s, the values are")
        vy = float(q["end"][4])
        T.eq(rf"\dot{{x}}={power(q['miss'], 4)}\,,\qquad\dot{{y}}={number(vy, 5)}\,,\qquad\ddot{{x}}={number(q['acc'], 5)}")
        a2, a4 = q["stm"][1, 3:], q["stm"][3, 3:]
        z = q["acc"] / vy
        T.eq(rf"\mathbf{{a}}={numbers(a4, 3)}{'-' if z >= 0 else '+'}{number(abs(z), 5)}{numbers(a2, 3)}={numbers(q['a'], 3)}")
        T.eq(rf"\mathbf{{a}}\cdot\mathbf{{a}}={dot(q['a'], q['a'], 3, 3)}={number(q['a'] @ q['a'], 1)}")
        s, before = q["step"] * ms * 100.0, q["dv"] * ms * 100.0
        start = np.linalg.norm(before) > 0
        if start:
            T.par("Because of the strong instability of this orbit, the manoeuvre is first computed for the earlier crossings. The result is the initial approximation for this crossing, and it is included in the trajectory above:")
            T.eq(rf"\Delta\mathbf{{v}}_0={numbers(before, 4)}\ \mathrm{{cm/s}}")
            T.par("The correction added to it is")
        name = r"\delta" if start else r"\Delta"
        T.eq(rf"{name}\mathbf{{v}}=-\frac{{{power(q['miss'], 4)}}}{{{number(q['a'] @ q['a'], 1)}}}\,\mathbf{{a}}\cdot{number(ms * 100.0, 0)}\ \mathrm{{cm/s}}={numbers(s, 4)}\ \mathrm{{cm/s}}")
        rows = [rf"\mathrm{{step\ {j}}}:&\quad\dot{{x}}={_mm(t['miss'] * ms * 1e3)}" for j, t in enumerate(f["trace"])]
        T.par(rf"The remaining $\dot{{x}}$ at the crossing in the successive iterations is")
        T.lines(rows)
        T.par("and the resulting manoeuvre is")
        v = f["dv"] * ms * 100.0
        squares = "+".join(f"({number(q, 4)})^2" for q in v)
        T.eq(rf"\Delta\mathbf{{v}}={numbers(v, 4)}\ \mathrm{{cm/s}}")
        T.eq(rf"|\Delta\mathbf{{v}}|=\sqrt{{{squares}}}={number(np.linalg.norm(v), 4)}\ \mathrm{{cm/s}}")
    T.head("Monte Carlo simulation of the annual cost", False)
    n = len(r["times_days"])
    T.par(f"The manoeuvre is applied with an execution error, and the state is propagated with the full equations of motion to the location of the next manoeuvre. This sequence comprises {n} manoeuvres in {number(r['years'] * 365.25, 1)} days, "
          f"and it is repeated in {r['trials']} trials with different random errors (Muralidharan 2021, Sect. 5.1). The errors of all components are independent and normally distributed with zero mean and the standard deviations")
    T.lines([rf"\text{{position}}&\quad{number(e['position_km'], 3)}\ \mathrm{{km}}", rf"\text{{velocity}}&\quad{number(e['velocity_cms'], 3)}\ \mathrm{{cm/s}}",
             rf"\text{{manoeuvre}}&\quad{number(e['burn_percent'], 2)}\ \%\ \text{{of its magnitude}}"])
    if r["kept"]:
        c = r["cost"][r["alive"]]
        T.par("The annual cost is the sum of the magnitudes of all manoeuvres divided by the duration in years. For the first trial" + (" that remains in the vicinity of the orbit" if not r["alive"][0] else "") + " it is")
        i = int(np.nonzero(r["alive"])[0][0])
        total = float(r["burns"][:, i].sum())
        T.eq(rf"\frac{{\sum|\Delta\mathbf{{v}}|}}{{\mathrm{{years}}}}=\frac{{{number(total, 4)}}}{{{number(r['years'], 4)}}}={number(total / r['years'], 3)}\ \mathrm{{m/s\ per\ year}}")
        T.par(rf"The mean $\bar{{c}}$ and the standard deviation $s$ of the {len(c)} trials (Muralidharan 2021, Eqs. 4.10 and 4.11), and half the width of the 95 % confidence interval of the mean, 1.96 times its standard error (Eq. 5.14 and Sect. 5.4.1 there), are")
        sd = float(c.std(ddof=1)) if len(c) > 1 else 0.0
        T.eq(rf"\bar{{c}}={number(c.mean(), 3)}\ \mathrm{{m/s}}\,,\qquad s={number(sd, 3)}\ \mathrm{{m/s}}\,,\qquad1.96\,\frac{{s}}{{\sqrt{{{len(c)}}}}}=1.96\cdot\frac{{{number(sd, 3)}}}{{\sqrt{{{len(c)}}}}}={number(1.96 * sd / np.sqrt(len(c)), 3)}\ \mathrm{{m/s}}")
        T.par(f"The 95th percentile of the annual cost is {number(r['p95'], 3)} m/s, that is, 95 % of the trials require less than this value.")
    if r["kept"] < r["trials"]:
        T.par(f"{r['trials'] - r['kept']} of {r['trials']} trials failed and are excluded from these averages. A trial has failed if the distance from the orbit exceeds {r['limit_km']:,.0f} km, if the trajectory reaches the surface of a body, or if no manoeuvre was found that satisfies the "
              "condition at the crossing. A larger number of manoeuvres per revolution or a different target horizon can reduce the number of failed trials.")
    T.head("Limits of the model")
    T.par("The dynamical model is the circular restricted three-body problem. The gravitational attraction of the Sun or of other bodies, the eccentricity of the orbit of the primaries, the solar radiation pressure and manoeuvres for the desaturation of reaction wheels are not included, "
          "so that the computed cost does not contain their contributions.")
    T.par(f"<b>Sources.</b> {SOURCES}")
    return T.html()


def _mm(v):
    return rf"{number(v, 3)}\ \mathrm{{mm/s}}" if 1e-3 <= abs(v) < 1e5 else rf"{power(v, 2)}\ \mathrm{{mm/s}}"
