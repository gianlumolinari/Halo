"""One transfer to a periodic orbit explained: every step in symbols, then with the numbers of the transfer."""
from __future__ import annotations

import numpy as np

from ..orbit_transfer import Home
from .frames_text import Text, add, dot, number, numbers

ARROW = r"\ \Rightarrow\ "


def _vec(name, sub=""):
    return rf"\mathbf{{{name}}}" + (f"_{{{sub}}}" if sub else "")


def _norm(v, d, unit=""):
    """|v| written out: the root of the sum of squares."""
    s = "+".join(f"({number(x, d)})^2" for x in v)
    return rf"\sqrt{{{s}}}={number(np.linalg.norm(v), d)}" + (rf"\ \mathrm{{{unit}}}" if unit else "")


def _question(T, t, names):
    home, h = names["home"], t.notes["h_km"]
    burns = len(t.burns)
    T.head("The question", False)
    T.par(f"A spacecraft circles {names['the_home']} {h:,.0f} km above the ground. Which burns take it to the chosen orbit, and how large are they? There are "
          f"{'three' if burns == 3 else 'two'}: one to leave the parking orbit, " + (f"one close to {names['the_other']}, " if burns == 3 else "") +
          ("one to enter the orbit." if t.side == 0 else "one to enter the stable manifold of the orbit, which leads to it without a further burn."))
    d = r"+".join(rf"|\Delta\mathbf{{v}}_{k + 1}|" for k in range(burns))
    T.eq(rf"\text{{smallest}}\quad {d}\qquad\text{{with}}\quad r_p=R_{{\mathrm{{{home}}}}}+h\,,\quad t\leq t_{{\max}}")
    T.par(rf"$r_p$ is the closest approach to {names['the_home']}, followed back in time from the orbit. A burn along the velocity is the cheapest way to leave a circle, "
          "so the transfer must touch the parking orbit at its closest point, where the velocity is at a right angle to the radius.")


def _target(T, t, names):
    o, m, n = t.orbit, t.orbit.model, t.notes
    day = m.tstar / 86400.0
    T.head("Where the orbit is reached")
    T.par(rf"The orbit has the period $T={number(o.period * day, 4)}$ days. Its points are counted by the fraction $\tau$ of the period since the start of the "
          rf"orbit; the transfer arrives at $\tau={number(t.phase, 4)}$. The state there, $x,y,z$ in units of {m.lstar:,.0f} km and "
          rf"$\dot x,\dot y,\dot z$ in units of {number(m.vstar, 5)} km/s, in the axes that turn with the two bodies:")
    T.eq(rf"{_vec('x', 'o')}={numbers(n['on_orbit'])}")
    if t.side == 0:
        return
    d = (n["reached"] - n["on_orbit"]) * m.lstar / n["eps_km"]
    T.head("The way in: the stable manifold")
    T.par(r"A point close to the orbit, moved by a small $\delta\mathbf{x}$, is moved by $\Phi(T)\,\delta\mathbf{x}$ one period later. $\Phi(T)$ is the monodromy matrix. "
          r"One of its eigenvectors, $\mathbf{d}$, shrinks:")
    lam = n["multiplier"]
    T.eq(rf"\Phi(T)\,\mathbf{{d}}=\frac{{1}}{{\lambda}}\,\mathbf{{d}}\,,\qquad\lambda={number(lam, 3)}")
    T.par(rf"A spacecraft moved along $\mathbf{{d}}$ by {n['eps_km']:,.0f} km is therefore {n['eps_km'] / lam:,.3g} km from the orbit one period later, with no burn. "
          rf"With the length of the position part of $\mathbf{{d}}$ equal to 1, the state followed back in time is")
    eps = n["eps_km"] / m.lstar
    T.eq(rf"{_vec('x', 'm')}={_vec('x', 'o')}{'+' if t.side > 0 else '-'}\varepsilon\,\mathbf{{d}}={numbers(n['reached'])}\,,\qquad"
         rf"\varepsilon=\frac{{{number(n['eps_km'], 0)}}}{{{number(m.lstar, 0)}}}={number(eps, 7)}\,,\quad\mathbf{{d}}={numbers(d * t.side, 4)}")
    T.par(f"The spacecraft is on this path for the last {number(t.coast_days, 2)} days.")


def _arrival(T, t, k):
    m, b = t.orbit.model, t.burns[-1]
    V = m.vstar
    v0, dv = b["x"][3:] * V, b["dv"]
    T.head("The burn onto the orbit" if t.side == 0 else "The burn onto the manifold")
    T.par("Both paths pass through the same point; only the velocities differ. In km/s, in the turning axes:")
    T.eq(rf"\Delta\mathbf{{v}}_{k}=\mathbf{{v}}_{{\mathrm{{after}}}}-\mathbf{{v}}_{{\mathrm{{before}}}}={numbers(v0 + dv)}-{numbers(v0)}={numbers(dv)}")
    T.eq(rf"|\Delta\mathbf{{v}}_{k}|={_norm(dv, 6, 'km/s')}")
    T.par(r"In axes that do not turn, both velocities get the same extra term $\hat{\mathbf{z}}\times\mathbf{r}$, because the point is the same. Their difference, the burn, does not change.")


def _moon(T, t, names):
    m, b = t.orbit.model, t.burns[1]
    home = Home(m)
    k = 1 - home.index
    body = m.primary_positions()[k]
    V, L = m.vstar, m.lstar
    gm = L**3 / m.tstar**2 * (m.mu if k else 1 - m.mu)
    r = b["x"][:3] - body
    v = b["x"][3:] + np.cross([0, 0, 1.0], r)
    v0, dv = v * V, b["dv"]
    v1 = v0 + dv
    d = np.linalg.norm(r) * L
    T.head(f"The burn near {names['the_other']}")
    T.par(f"The position from the centre of {names['the_other']} and the velocity in axes that do not turn:")
    T.eq(rf"\mathbf{{r}}={numbers(r * L, 1)}\ \mathrm{{km}}\,,\quad|\mathbf{{r}}|={number(d, 1)}\ \mathrm{{km}}\,,\qquad"
         rf"\mathbf{{v}}=V\,(\dot{{\mathbf{{r}}}}+\hat{{\mathbf{{z}}}}\times\mathbf{{r}})={numbers(v0)}\ \mathrm{{km/s}}")
    T.par(f"That is {number(t.flyby_altitude, 0)} km above the surface. The burn and its size:")
    T.eq(rf"\Delta\mathbf{{v}}_2={numbers(dv)}\ \mathrm{{km/s}}\,,\qquad|\Delta\mathbf{{v}}_2|={_norm(dv, 6, 'km/s')}")
    e0, e1 = 0.5 * v0 @ v0 - gm / d, 0.5 * v1 @ v1 - gm / d
    T.par(rf"Why there: the burn changes the energy relative to {names['the_other']} by $\mathbf{{v}}\cdot\Delta\mathbf{{v}}+\frac{{1}}{{2}}|\Delta\mathbf{{v}}|^2$, which grows with the "
          f"speed, and the speed is largest close to {names['the_other']}.")
    a, c = float(v0 @ dv), 0.5 * float(dv @ dv)
    T.lines([rf"\Delta E&=\mathbf{{v}}\cdot\Delta\mathbf{{v}}_2+\frac{{1}}{{2}}|\Delta\mathbf{{v}}_2|^2",
             rf"&={dot(v0, dv, 5, 5)}+\frac{{1}}{{2}}\cdot{number(np.linalg.norm(dv), 6)}^2",
             rf"&={add(a, c, digits=4)}={number(a + c, 4)}\ \mathrm{{km^2/s^2}}"])
    T.par(rf"The energy $v^2/2-GM/r$ goes from {number(e0, 4)} to {number(e1, 4)} km²/s²: " +
          ("the spacecraft is still faster than escape speed there." if e1 > 0 else "below zero, so it stays near the Moon for a while.") if names["other"] == "Moon" else "")


def _departure(T, t, names):
    m = t.orbit.model
    home = Home(m)
    L, V = m.lstar, m.vstar
    p = t.arcs[0][0]
    r, v = home.relative(p)
    d, speed = float(np.linalg.norm(r)) * L, float(np.linalg.norm(v)) * V
    c = home.center[0]
    T.head(f"The departure from {names['the_home']}")
    T.par(f"Followed back from there, the path reaches its closest point to {names['the_home']} {number(t.days, 3)} days before the arrival on the orbit:")
    T.eq(rf"{_vec('x', 'p')}={numbers(p)}")
    T.par(rf"{names['the_home'][0].upper() + names['the_home'][1:]} stands at $x={number(c, 7)}$. The position from its centre:")
    T.eq(rf"\mathbf{{r}}={numbers(p[:3], 7)}-{numbers([c, 0, 0], 7)}={numbers(r, 7)}{ARROW}|\mathbf{{r}}|={number(np.linalg.norm(r), 7)}\,,\quad"
         rf"{number(np.linalg.norm(r), 7)}\cdot{number(L, 0)}={number(d, 1)}\ \mathrm{{km}}")
    T.par(rf"This is $R+h={number(home.radius, 1)}+{number(d - home.radius, 1)}$ km, as asked. The axes turn once per revolution, at a rate of 1 in the units used here, so the "
          r"velocity in axes that do not turn has the extra term $\hat{\mathbf{z}}\times\mathbf{r}=(-r_y,\ r_x,\ 0)$:")
    T.eq(rf"\mathbf{{v}}={numbers(p[3:])}+{numbers([-r[1], r[0], 0.0])}={numbers(v)}")
    T.eq(rf"v_p=|\mathbf{{v}}|\,V={number(np.linalg.norm(v), 6)}\cdot{number(V, 6)}={number(speed, 5)}\ \mathrm{{km/s}}")
    T.par(rf"It is at a right angle to the radius: $\mathbf{{r}}\cdot\mathbf{{v}}={number(abs(float(r @ v)), 9)}$.")
    vc = np.sqrt(home.gm / d)
    if home.index:
        out = np.sqrt(speed**2 - 2 * (home.gm_model - home.gm) / d)
        T.par(r"In this model the smaller body has the mass of the Earth and the Moon together. Near the Earth only the Earth pulls, so the speed is corrected to keep "
              r"the energy $v^2/2-GM/r$:")
        T.lines([r"v_1&=\sqrt{v_p^2-\frac{2\,(GM_{\mathrm{model}}-GM)}{r}}",
                 rf"&=\sqrt{{{number(speed, 5)}^2-\frac{{2\cdot({number(home.gm_model, 1)}-{number(home.gm, 1)})}}{{{number(d, 1)}}}}}={number(out, 5)}\ \mathrm{{km/s}}"])
        first = "v_1"
    else:
        out, first = speed, "v_p"
    T.par("The speed on the circular parking orbit, and the burn along it:")
    T.eq(rf"v_c=\sqrt{{\frac{{GM}}{{r}}}}=\sqrt{{\frac{{{number(home.gm, 1)}}}{{{number(d, 1)}}}}}={number(vc, 5)}\ \mathrm{{km/s}}")
    T.eq(rf"|\Delta\mathbf{{v}}_1|={first}-v_c={number(out, 5)}-{number(vc, 5)}={number(out - vc, 5)}\ \mathrm{{km/s}}")
    h = np.cross(r, v)
    T.par("The plane of the parking orbit has the normal $\\mathbf{h}=\\mathbf{r}\\times\\mathbf{v}$. Its angle to the plane in which the two bodies move:")
    T.eq(rf"\cos i=\frac{{h_z}}{{|\mathbf{{h}}|}}=\frac{{{number(h[2], 7)}}}{{{number(np.linalg.norm(h), 7)}}}={number(h[2] / np.linalg.norm(h), 5)}{ARROW}i={number(t.inclination, 2)}°")


def _sum(T, t):
    T.head("The burns of this transfer", False)
    s = [round(1e3 * float(np.linalg.norm(b["dv"])), 1) for b in t.burns]
    T.eq("+".join(rf"|\Delta\mathbf{{v}}_{k + 1}|" for k in range(len(s))) + "=" + add(*s, digits=1) + rf"={number(sum(s), 1)}\ \mathrm{{m/s}}")
    T.par(f"in {number(t.days, 2)} days: " + ", ".join(f"{b['name'].lower()} on day {number(b['day'], 2)}" for b in t.burns) + ". The parking orbit is reached by the rocket, whose "
          "upper stage usually makes the first burn as well; the spacecraft itself makes the others.")


def _method(T, t):
    T.head("How it was found")
    if len(t.burns) == 3:
        T.par("Sixty thousand states close to the second body, taken at random, are followed back in time and forward in time. Those that come close to the parking orbit on one side and "
              r"to the target orbit on the other are first guesses. The unknowns are then the state at the flyby $\mathbf{x}_f$, the burn there, the time $t_2$ to the orbit and $\tau$:")
        T.eq(r"\min\ \sum_k|\Delta\mathbf{v}_k|\qquad\text{with}\quad r_p(\mathbf{x}_f)=R+h\,,\quad\mathbf{r}(t_2)=\mathbf{r}_o(\tau)\,,\quad h_f\geq h_{\min}\,,\quad t\leq t_{\max}")
        T.par("If the inclination of the parking orbit is given, $i=i_0$ is one more condition. The problem is solved by sequential quadratic programming (SciPy's SLSQP) with derivatives by central differences. The best solution found is a local minimum: another one may be cheaper.")
        return
    T.par(r"For 60 values of $\tau$ and 48 times spent on the manifold, a burn of size $s$ along the velocity is taken off at the end of the path, and the path is followed back to its closest "
          r"point to the home body. Its distance is a function of one number, and the size wanted is a root of it:")
    T.eq(r"f(s)=r_p\left(\mathbf{x}_m-s\,\hat{\mathbf{v}}\right)-(R+h)=0")
    T.par("The roots are the dots in the plot of cost against flight time. The best of them start a minimisation in which the burn may also point elsewhere:")
    T.eq(r"\min\ |\Delta\mathbf{v}_1|+|\Delta\mathbf{v}_2|\quad\text{over}\ \tau,\ t_m,\ \Delta\mathbf{v}_2\qquad\text{with}\quad r_p=R+h\,,\quad t\leq t_{\max}")
    T.par("The result is a local minimum: another one may be cheaper. The model has no date. In the real system the Moon's orbit is an ellipse and the Sun pulls too; the page Model "
          "fidelity shows how much that changes a path.")
    T.par("<b>Sources.</b> Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), section 3.3, for the search backwards from the orbit with a burn along the velocity" +
          ("." if len(t.burns) == 2 else ". Ueda, IAC-26-C1.7.1 (2026), for transfers with a burn near the Moon."))


def names_of(model):
    home = Home(model)
    other = model.primaries[1 - home.index].title()
    the = lambda n: n if n in ("Venus", "Mars", "Jupiter", "Saturn", "Neptune", "Pluto", "Mercury", "Uranus") else f"the {n}"      # noqa: E731
    h = home.name.title()
    return dict(home=h, the_home=the(h), other=other, the_other=the(other))


def transfer_html(t, theme="dark", title=""):
    """The whole derivation for one halo.orbit_transfer.Transfer."""
    T, names = Text(theme), names_of(t.orbit.model)
    T.title(title or f"Transfer in {t.days:.2f} days")
    _question(T, t, names)
    _sum(T, t)
    _target(T, t, names)
    _arrival(T, t, len(t.burns))
    if len(t.burns) == 3:
        _moon(T, t, names)
    _departure(T, t, names)
    _method(T, t)
    return T.html()
