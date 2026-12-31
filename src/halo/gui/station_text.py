"""How the cost of staying on an orbit is computed: every step in symbols, then with the numbers of the first simulated burn."""
from __future__ import annotations

import numpy as np

from .frames_text import Text, dot, number, numbers, power

SOURCES = ("Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), section 6.6.2.4. Muralidharan, Stretching Directions in Cislunar Space: "
           "Stationkeeping and an Application to Transfer Trajectory Design, PhD thesis, Purdue University (2021), chapter 5.")


def _revs(h):
    return f"{h:g} revolution{'' if h == 1 else 's'}"


def station_html(r, theme="dark"):
    """`r` is the result of halo.station_keeping.simulate."""
    T = Text(theme)
    o, m, e, f = r["orbit"], r["orbit"].model, r["errors"], r["first"]
    day, ms = m.tstar / 86400.0, m.vstar * 1e3
    T.title("What does it cost to stay on this orbit?")
    T.head("The question", False)
    T.par("The position and the velocity of a spacecraft are never known exactly and no burn is exact. On this orbit an error becomes "
          rf"{number(abs(np.abs(o.eig()[0]).max()), 1)} times larger in one revolution of {number(o.period * day, 2)} days, so small burns are needed again and again. How much do they add up to in a year?")
    T.head("What a burn aims at")
    k = r["burns_per_rev"]
    T.par(r"The orbit is its own mirror image in the $xz$ plane, so it crosses this plane at a right angle: at $y=0$ also $\dot{x}=0$ and $\dot{z}=0$. A trajectory that has left the orbit "
          rf"crosses with $\dot{{x}}\neq0$, and the further it goes the larger $\dot{{x}}$ becomes. Each burn makes $\dot{{x}}$ zero at one crossing in the future, here "
          rf"{_revs(r['look_ahead'])} ahead. There {'is one burn' if k == 1 else f'are {k} burns'} per revolution, the first where the orbit crosses the plane far from the smaller body. "
          "The burn does not aim at a certain point or time: a further condition can only make it larger, never smaller.")
    q = f["trace"][0] if f["trace"] else None
    T.head("What a burn does to that crossing")
    T.par(r"A small burn $\Delta\mathbf{v}$ changes the state at the time $t_c$ of the crossing by columns 4 to 6 of the state transition matrix $\Phi(t_c)$. It also moves the crossing by "
          r"$\delta t$. To first order")
    T.eq(r"\delta y=\Phi_{2v}\,\Delta\mathbf{v}+\dot{y}\,\delta t=0\,,\qquad\delta\dot{x}=\Phi_{4v}\,\Delta\mathbf{v}+\ddot{x}\,\delta t")
    T.par(r"$\Phi_{2v}$ and $\Phi_{4v}$ are the last three elements of rows 2 and 4. The first equation gives $\delta t=-\Phi_{2v}\,\Delta\mathbf{v}/\dot{y}$; put into the second one")
    T.eq(r"\delta\dot{x}=\mathbf{a}\cdot\Delta\mathbf{v}\,,\qquad\mathbf{a}=\Phi_{4v}-\frac{\ddot{x}}{\dot{y}}\,\Phi_{2v}")
    T.head("The smallest burn", False)
    T.par(r"One condition, $\mathbf{a}\cdot\Delta\mathbf{v}=-\dot{x}$, for three numbers. A part of $\Delta\mathbf{v}$ at a right angle to $\mathbf{a}$ changes nothing at the crossing and only costs "
          r"propellant, so the smallest burn is along $\mathbf{a}$, $\Delta\mathbf{v}=c\,\mathbf{a}$, and")
    T.eq(r"c\;\mathbf{a}\cdot\mathbf{a}=-\dot{x}\qquad\Rightarrow\qquad\Delta\mathbf{v}=-\frac{\dot{x}}{\mathbf{a}\cdot\mathbf{a}}\,\mathbf{a}")
    T.par("These are equations 6.1 to 6.5 of Parker and Anderson. The equations of motion are not linear, so the step is repeated with the new trajectory until "
          r"$\dot{x}$ is below 1 mm/s.")
    if q is not None:
        T.head("The first burn in numbers")
        est = f["known"] - f["true"]
        T.par("In the first trial the spacecraft starts off the orbit by a random error" + (", and navigation reports a state that is wrong by" if r["estimated"] else ". Navigation knows the state"))
        if r["estimated"]:
            d, w = est[:3] * m.lstar, est[3:] * ms * 100.0
            T.eq(rf"\delta\mathbf{{r}}={numbers(d, 3)}\ \mathrm{{km}}\,,\qquad\delta\mathbf{{v}}={numbers(w, 3)}\ \mathrm{{cm/s}}")
        T.par(rf"From the reported state the trajectory is followed for $t_c={number(q['time'], 5)}$ units of time, {number(q['time'] * day, 3)} days, to the crossing. There, in the units of the problem "
              rf"(speeds in {number(ms, 2)} m/s),")
        vy = float(q["end"][4])
        T.eq(rf"\dot{{x}}={power(q['miss'], 4)}\,,\qquad\dot{{y}}={number(vy, 5)}\,,\qquad\ddot{{x}}={number(q['acc'], 5)}")
        a2, a4 = q["stm"][1, 3:], q["stm"][3, 3:]
        z = q["acc"] / vy
        T.eq(rf"\mathbf{{a}}={numbers(a4, 3)}{'-' if z >= 0 else '+'}{number(abs(z), 5)}{numbers(a2, 3)}={numbers(q['a'], 3)}")
        T.eq(rf"\mathbf{{a}}\cdot\mathbf{{a}}={dot(q['a'], q['a'], 3, 3)}={number(q['a'] @ q['a'], 1)}")
        s, before = q["step"] * ms * 100.0, q["dv"] * ms * 100.0
        start = np.linalg.norm(before) > 0
        if start:
            T.par("On an orbit this unstable the burn is first found for the crossings before this one. That burn is the start here, and the trajectory above contains it:")
            T.eq(rf"\Delta\mathbf{{v}}_0={numbers(before, 4)}\ \mathrm{{cm/s}}")
            T.par("The step is added to it:")
        name = r"\delta" if start else r"\Delta"
        T.eq(rf"{name}\mathbf{{v}}=-\frac{{{power(q['miss'], 4)}}}{{{number(q['a'] @ q['a'], 1)}}}\,\mathbf{{a}}\cdot{number(ms * 100.0, 0)}\ \mathrm{{cm/s}}={numbers(s, 4)}\ \mathrm{{cm/s}}")
        rows = [rf"\mathrm{{step\ {j}}}:&\quad\dot{{x}}={_mm(t['miss'] * ms * 1e3)}" for j, t in enumerate(f["trace"])]
        T.par(rf"What is left of $\dot{{x}}$ at the crossing after each repetition:")
        T.lines(rows)
        v = f["dv"] * ms * 100.0
        squares = "+".join(f"({number(q, 4)})^2" for q in v)
        T.eq(rf"\Delta\mathbf{{v}}={numbers(v, 4)}\ \mathrm{{cm/s}}")
        T.eq(rf"|\Delta\mathbf{{v}}|=\sqrt{{{squares}}}={number(np.linalg.norm(v), 4)}\ \mathrm{{cm/s}}")
    T.head("A year, many times", False)
    n = len(r["times_days"])
    T.par(f"The burn is made with its own error, the spacecraft flies on to the place of the next burn with the full equations of motion, and so on: {n} burns in {number(r['years'] * 365.25, 1)} days. "
          f"All of this is repeated {r['trials']} times with other random errors. The errors are normal deviates, one for each component, with these standard deviations:")
    T.lines([rf"\text{{position}}&\quad{number(e['position_km'], 3)}\ \mathrm{{km}}", rf"\text{{velocity}}&\quad{number(e['velocity_cms'], 3)}\ \mathrm{{cm/s}}",
             rf"\text{{burn}}&\quad{number(e['burn_percent'], 2)}\ \%\ \text{{of its size}}"])
    if r["kept"]:
        c = r["cost"][r["alive"]]
        T.par("For the first trial that stays on the orbit:" if not r["alive"][0] else "For the first trial:")
        i = int(np.nonzero(r["alive"])[0][0])
        total = float(r["burns"][:, i].sum())
        T.eq(rf"\frac{{\sum|\Delta\mathbf{{v}}|}}{{\mathrm{{years}}}}=\frac{{{number(total, 4)}}}{{{number(r['years'], 4)}}}={number(total / r['years'], 3)}\ \mathrm{{m/s\ per\ year}}")
        T.par(rf"The mean of {len(c)} trials with their standard deviation $s$, and the 95 % interval of this mean:")
        sd = float(c.std(ddof=1)) if len(c) > 1 else 0.0
        T.eq(rf"\bar{{c}}={number(c.mean(), 3)}\ \mathrm{{m/s}}\,,\qquad s={number(sd, 3)}\ \mathrm{{m/s}}\,,\qquad1.96\,\frac{{s}}{{\sqrt{{{len(c)}}}}}=1.96\cdot\frac{{{number(sd, 3)}}}{{\sqrt{{{len(c)}}}}}={number(1.96 * sd / np.sqrt(len(c)), 3)}\ \mathrm{{m/s}}")
        T.par(f"95 of 100 trials need less than {number(r['p95'], 3)} m/s in a year. A budget is usually made with such a number, not with the mean.")
    if r["kept"] < r["trials"]:
        T.par(f"{r['trials'] - r['kept']} of {r['trials']} trials did not stay on the orbit: they were more than {r['limit_km']:,.0f} km away, hit a body, or no burn could reach the crossing. "
              "They are not in the averages. More burns per revolution or another look-ahead time help.")
    T.head("What is left out")
    T.par("The model is the circular restricted three-body problem: no Sun, a circular orbit of the smaller body, no solar radiation pressure, no burns that empty the reaction wheels. "
          "In flight each of these adds to the cost.")
    T.par(f"<b>Sources.</b> {SOURCES}")
    return T.html()


def _mm(v):
    return rf"{number(v, 3)}\ \mathrm{{mm/s}}" if 1e-3 <= abs(v) < 1e5 else rf"{power(v, 2)}\ \mathrm{{mm/s}}"
