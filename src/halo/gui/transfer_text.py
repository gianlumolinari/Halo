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
    T.head("Statement of the problem", False)
    T.par(f"Consider a spacecraft in a circular parking orbit about {names['the_home']} at the altitude $h={h:,.0f}$ km. A transfer to the selected periodic orbit of the circular restricted three-body "
          rf"problem (CR3BP) with the smallest total $\Delta v$ is sought. It consists of {'three' if burns == 3 else 'two'} impulsive manoeuvres: the departure from the parking orbit, " +
          (f"a manoeuvre close to {names['the_other']}, " if burns == 3 else "") + "and the insertion into " +
          ("the periodic orbit." if t.side == 0 else "the stable manifold of the periodic orbit, on which the spacecraft approaches the orbit without a further manoeuvre."))
    d = r"+".join(rf"|\Delta\mathbf{{v}}_{k + 1}|" for k in range(burns))
    T.eq(rf"\min\ {d}\qquad\text{{with}}\quad r_p=R_{{\mathrm{{{home}}}}}+h\,,\quad t\leq t_{{\max}}")
    T.par(rf"Here $R_{{\mathrm{{{home}}}}}$ is the radius of {names['the_home']}, $t$ is the time of flight, and $r_p$ is the periapsis radius about {names['the_home']} of the trajectory that is propagated backwards in time from "
          r"the periodic orbit. For a given change of the energy, the manoeuvre of smallest magnitude is parallel to the velocity (Curtis, eq. 6.11). The transfer is therefore required to be tangent to the parking "
          "orbit at its periapsis, where the velocity is perpendicular to the position vector.")


def _target(T, t, names):
    o, m, n = t.orbit, t.orbit.model, t.notes
    day = m.tstar / 86400.0
    T.head("Arrival state on the periodic orbit")
    T.par(rf"The orbit has the period $T={number(o.period * day, 4)}$ days. Its states are parametrised by the phase $\tau$, the fraction of the period that has elapsed since the initial state of the "
          rf"orbit, and the transfer arrives at $\tau={number(t.phase, 4)}$. In the rotating frame, with the position $x,y,z$ in units of {m.lstar:,.0f} km and the velocity "
          rf"$\dot x,\dot y,\dot z$ in units of {number(m.vstar, 5)} km/s, the state at this phase is")
    T.eq(rf"{_vec('x', 'o')}={numbers(n['on_orbit'])}")
    if t.side == 0:
        return
    d = (n["reached"] - n["on_orbit"]) * m.lstar / n["eps_km"]
    T.head("Approach along the stable manifold")
    T.par(r"In the linear approximation, a displacement $\delta\mathbf{x}$ from the orbit is mapped to $\Phi(T)\,\delta\mathbf{x}$ after one period, where $\Phi(T)$ is the monodromy matrix (Koon et al., "
          r"eqs. 4.2.3 and 4.3.1). Since this matrix is symplectic, the unstable eigenvalue $\lambda$ has the reciprocal eigenvalue $1/\lambda$ (Koon et al., section 4.3). Its eigenvector $\mathbf{d}$ is the "
          "stable direction:")
    lam = n["multiplier"]
    T.eq(rf"\Phi(T)\,\mathbf{{d}}=\frac{{1}}{{\lambda}}\,\mathbf{{d}}\,,\qquad\lambda={number(lam, 3)}")
    T.par(rf"In this approximation, a displacement of {n['eps_km']:,.0f} km along $\mathbf{{d}}$ decreases to {n['eps_km'] / lam:,.3g} km after one period without a manoeuvre. "
          rf"The eigenvector is normalised such that its position components have unit norm. The initial state of the propagation backwards in time is then (Howell, Barden and Lo, eq. 1)")
    eps = n["eps_km"] / m.lstar
    T.eq(rf"{_vec('x', 'm')}={_vec('x', 'o')}{'+' if t.side > 0 else '-'}\varepsilon\,\mathbf{{d}}={numbers(n['reached'])}\,,\qquad"
         rf"\varepsilon=\frac{{{number(n['eps_km'], 0)}}}{{{number(m.lstar, 0)}}}={number(eps, 7)}\,,\quad\mathbf{{d}}={numbers(d * t.side, 4)}")
    T.par(f"The final {number(t.coast_days, 2)} days of the transfer are spent on this trajectory of the stable manifold.")


def _arrival(T, t, k):
    m, b = t.orbit.model, t.burns[-1]
    V = m.vstar
    v0, dv = b["x"][3:] * V, b["dv"]
    T.head("Insertion into the periodic orbit" if t.side == 0 else "Insertion into the stable manifold")
    T.par("The arcs before and after the manoeuvre have the same position and differ in velocity only. In the rotating frame and in km/s, the manoeuvre is")
    T.eq(rf"\Delta\mathbf{{v}}_{k}=\mathbf{{v}}_{{\mathrm{{after}}}}-\mathbf{{v}}_{{\mathrm{{before}}}}={numbers(v0 + dv)}-{numbers(v0)}={numbers(dv)}")
    T.eq(rf"|\Delta\mathbf{{v}}_{k}|={_norm(dv, 6, 'km/s')}")
    T.par(r"The transformation to the inertial frame adds the same term $\hat{\mathbf{z}}\times\mathbf{r}$ to both velocities (Curtis, eq. 1.66), because the position is the same. The difference of the velocities "
          "is therefore independent of the choice between the two frames.")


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
    T.head(f"Manoeuvre near {names['the_other']}")
    T.par(f"The position relative to the centre of {names['the_other']} and the relative velocity in non-rotating axes, where $V$ is the unit of velocity, are")
    T.eq(rf"\mathbf{{r}}={numbers(r * L, 1)}\ \mathrm{{km}}\,,\quad|\mathbf{{r}}|={number(d, 1)}\ \mathrm{{km}}\,,\qquad"
         rf"\mathbf{{v}}=V\,(\dot{{\mathbf{{r}}}}+\hat{{\mathbf{{z}}}}\times\mathbf{{r}})={numbers(v0)}\ \mathrm{{km/s}}")
    T.par(f"The manoeuvre is applied at an altitude of {number(t.flyby_altitude, 0)} km. Its components and its magnitude are")
    T.eq(rf"\Delta\mathbf{{v}}_2={numbers(dv)}\ \mathrm{{km/s}}\,,\qquad|\Delta\mathbf{{v}}_2|={_norm(dv, 6, 'km/s')}")
    e0, e1 = 0.5 * v0 @ v0 - gm / d, 0.5 * v1 @ v1 - gm / d
    T.par(rf"An impulsive manoeuvre changes the specific energy relative to {names['the_other']} by $\mathbf{{v}}\cdot\Delta\mathbf{{v}}+\frac{{1}}{{2}}|\Delta\mathbf{{v}}|^2$ (Curtis, eq. 6.11). For a given "
          rf"$|\Delta\mathbf{{v}}|$ the change increases with the speed, which is largest near the periapsis:")
    a, c = float(v0 @ dv), 0.5 * float(dv @ dv)
    T.lines([rf"\Delta E&=\mathbf{{v}}\cdot\Delta\mathbf{{v}}_2+\frac{{1}}{{2}}|\Delta\mathbf{{v}}_2|^2",
             rf"&={dot(v0, dv, 5, 5)}+\frac{{1}}{{2}}\cdot{number(np.linalg.norm(dv), 6)}^2",
             rf"&={add(a, c, digits=4)}={number(a + c, 4)}\ \mathrm{{km^2/s^2}}"])
    T.par(rf"The two-body energy $v^2/2-GM/r$ relative to the Moon changes from {number(e0, 4)} to {number(e1, 4)} km²/s². " +
          ("It remains positive, and the osculating orbit about the Moon is hyperbolic." if e1 > 0 else "It is negative after the manoeuvre, and the osculating orbit about the Moon is elliptic.") if names["other"] == "Moon" else "")


def _departure(T, t, names):
    m = t.orbit.model
    home = Home(m)
    L, V = m.lstar, m.vstar
    p = t.arcs[0][0]
    r, v = home.relative(p)
    d, speed = float(np.linalg.norm(r)) * L, float(np.linalg.norm(v)) * V
    c = home.center[0]
    T.head(f"Departure from {names['the_home']}")
    T.par(f"The trajectory propagated backwards in time reaches its periapsis with respect to {names['the_home']} {number(t.days, 3)} days before the arrival on the orbit, with the state")
    T.eq(rf"{_vec('x', 'p')}={numbers(p)}")
    T.par(rf"{names['the_home'][0].upper() + names['the_home'][1:]} is located at $x={number(c, 7)}$. The position relative to its centre is")
    T.eq(rf"\mathbf{{r}}={numbers(p[:3], 7)}-{numbers([c, 0, 0], 7)}={numbers(r, 7)}{ARROW}|\mathbf{{r}}|={number(np.linalg.norm(r), 7)}\,,\quad"
         rf"{number(np.linalg.norm(r), 7)}\cdot{number(L, 0)}={number(d, 1)}\ \mathrm{{km}}")
    T.par(rf"The constraint $r_p=R+h={number(home.radius, 1)}+{number(d - home.radius, 1)}$ km is satisfied. The rotating frame has the angular velocity 1 in nondimensional units, so that the "
          r"velocity in non-rotating axes contains the additional term $\hat{\mathbf{z}}\times\mathbf{r}=(-r_y,\ r_x,\ 0)$ (Curtis, eq. 1.66):")
    T.eq(rf"\mathbf{{v}}={numbers(p[3:])}+{numbers([-r[1], r[0], 0.0])}={numbers(v)}")
    T.eq(rf"v_p=|\mathbf{{v}}|\,V={number(np.linalg.norm(v), 6)}\cdot{number(V, 6)}={number(speed, 5)}\ \mathrm{{km/s}}")
    T.par(rf"At the periapsis the velocity is perpendicular to the position vector, with the numerical value $|\mathbf{{r}}\cdot\mathbf{{v}}|={number(abs(float(r @ v)), 9)}$.")
    vc = np.sqrt(home.gm / d)
    if home.index:
        out = np.sqrt(speed**2 - 2 * (home.gm_model - home.gm) / d)
        T.par(r"In this model the smaller primary has the combined mass of the Earth and the Moon, with the parameter $GM_{\mathrm{model}}$. At the altitude of the parking orbit only the attraction of the Earth, with the "
              r"parameter $GM$, is relevant. The speed is therefore corrected such that the energy $v^2/2-GM/r$ is the same with both parameters:")
        T.lines([r"v_1&=\sqrt{v_p^2-\frac{2\,(GM_{\mathrm{model}}-GM)}{r}}",
                 rf"&=\sqrt{{{number(speed, 5)}^2-\frac{{2\cdot({number(home.gm_model, 1)}-{number(home.gm, 1)})}}{{{number(d, 1)}}}}}={number(out, 5)}\ \mathrm{{km/s}}"])
        first = "v_1"
    else:
        out, first = speed, "v_p"
    T.par("The speed on the circular parking orbit (Curtis, eq. 2.63) and the magnitude of the departure manoeuvre, which is parallel to the velocity, are")
    T.eq(rf"v_c=\sqrt{{\frac{{GM}}{{r}}}}=\sqrt{{\frac{{{number(home.gm, 1)}}}{{{number(d, 1)}}}}}={number(vc, 5)}\ \mathrm{{km/s}}")
    T.eq(rf"|\Delta\mathbf{{v}}_1|={first}-v_c={number(out, 5)}-{number(vc, 5)}={number(out - vc, 5)}\ \mathrm{{km/s}}")
    h = np.cross(r, v)
    T.par("The plane of the parking orbit has the normal vector $\\mathbf{h}=\\mathbf{r}\\times\\mathbf{v}$. Its inclination to the orbital plane of the primaries is")
    T.eq(rf"\cos i=\frac{{h_z}}{{|\mathbf{{h}}|}}=\frac{{{number(h[2], 7)}}}{{{number(np.linalg.norm(h), 7)}}}={number(h[2] / np.linalg.norm(h), 5)}{ARROW}i={number(t.inclination, 2)}^\circ")


def _sum(T, t):
    T.head("Manoeuvres of this transfer", False)
    s = [round(1e3 * float(np.linalg.norm(b["dv"])), 1) for b in t.burns]
    T.eq("+".join(rf"|\Delta\mathbf{{v}}_{k + 1}|" for k in range(len(s))) + "=" + add(*s, digits=1) + rf"={number(sum(s), 1)}\ \mathrm{{m/s}}")
    T.par(f"The time of flight is {number(t.days, 2)} days. The manoeuvres are applied at the following times: " + "; ".join(f"{b['name'].lower()}, day {number(b['day'], 2)}" for b in t.burns) + ". The injection into the "
          "parking orbit by the launch vehicle is not included. If the upper stage also performs the departure manoeuvre, only the subsequent manoeuvres are performed by the spacecraft.")


def _method(T, t):
    T.head("Numerical method")
    if len(t.burns) == 3:
        T.par("Sixty thousand random states close to the second body are propagated backwards and forwards in time. Those whose trajectories pass close to the parking orbit in the past and close to the target "
              r"orbit in the future are initial guesses. The unknowns of the subsequent optimisation are the state $\mathbf{x}_f$ at the flyby, the manoeuvre $\Delta\mathbf{v}_2$ applied there, the time $t_2$ from the "
              r"flyby to the orbit, and the phase $\tau$ of the arrival state $\mathbf{r}_o(\tau)$. With the flyby altitude $h_f$, the problem is")
        T.eq(r"\min\ \sum_k|\Delta\mathbf{v}_k|\qquad\text{with}\quad r_p(\mathbf{x}_f)=R+h\,,\quad\mathbf{r}(t_2)=\mathbf{r}_o(\tau)\,,\quad h_f\geq h_{\min}\,,\quad t\leq t_{\max}")
        T.par("If the inclination $i_0$ of the parking orbit is prescribed, $i=i_0$ is an additional constraint. The problem is solved by sequential quadratic programming (the implementation SLSQP of SciPy) with "
              r"derivatives by central differences. The solution is a local minimum, and transfers with a smaller total $\Delta v$ may exist.")
        _sources(T, t)
        return
    T.par(r"The initial guesses are computed for 60 values of the phase $\tau$ and 48 durations $t_m$ of the arc on the manifold. At the end of this arc, at the state $\mathbf{x}_m$, a manoeuvre of magnitude $s$ in the "
          r"direction $\hat{\mathbf{v}}$ of the velocity is subtracted, and the resulting state is propagated backwards in time to the first periapsis about the central body of the parking orbit. The periapsis radius is a "
          "function of the single variable $s$, and the required magnitude is a root of")
    T.eq(r"f(s)=r_p\left(\mathbf{x}_m-s\,\hat{\mathbf{v}}\right)-(R+h)=0")
    T.par(r"These roots are the points in the plot of total $\Delta v$ against time of flight. The best of them are the initial guesses of an optimisation in which the direction of the manoeuvre is also free:")
    T.eq(r"\min\ |\Delta\mathbf{v}_1|+|\Delta\mathbf{v}_2|\quad\text{over}\ \tau,\ t_m,\ \Delta\mathbf{v}_2\qquad\text{with}\quad r_p=R+h\,,\quad t\leq t_{\max}")
    T.par(r"The solution is a local minimum, and transfers with a smaller total $\Delta v$ may exist. The CR3BP is autonomous, so that no epoch is specified, and it includes neither the eccentricity of the relative orbit of the "
          "primaries nor the perturbations by other bodies. The effect of these simplifications on a trajectory is computed on the page Model fidelity.")
    _sources(T, t)


def _sources(T, t):
    T.par("<b>Sources.</b> " + ("Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), section 3.3, for the propagation backwards from the orbit and a manoeuvre along the velocity. " if len(t.burns) == 2 else
                                "Ueda, IAC-26-C1.7.1 (2026), for transfers with a manoeuvre near the Moon. ") +
          ("Howell, Barden and Lo, J. Astronaut. Sci. 45 (1997) 161, eq. (1), and Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design, sections 4.2 and 4.3, for the "
           "stable manifold. " if t.side else "") +
          "Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), eqs. (1.66), (2.63) and (6.11).")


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
