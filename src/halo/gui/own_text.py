"""How a trajectory from a file is compared with the dynamical models: the equations, then the numbers of the file."""
from __future__ import annotations

import numpy as np

from .. import model_change, spice, synodic
from .. import own_trajectory as OWN
from .frames_text import BODY, Text, date_html, number, numbers, power

SHORT = {"two": "two-body problem", "circular": "CR3BP", "nbody": "ephemeris model", "nbody+j2": "ephemeris model with J₂"}


def _label(key):
    """The name of a model inside a formula; the font of the formulas has no lowered figure, so the index of J2 is set in LaTeX."""
    name = SHORT[key]
    return rf"\text{{{name[:-2]}}}J_2" if name.endswith("J₂") else rf"\text{{{name}}}"


def _small(v, digits=3):
    if not np.isfinite(v):
        return r"\infty\ \text{(collision with a body)}"
    return number(v, digits) if 10.0**-digits <= abs(v) < 1e7 or v == 0 else power(v, 2)


def _root(v, digits):
    return r"\sqrt{" + "+".join(f"({number(q, digits)})^2" for q in v) + "}"


def _date(et):
    d = spice.et2utc(float(et), "ISOC", 0)
    return d[:10], d[11:19]


def _equations(T, own, keys):
    c = BODY[own.frame.centre]
    T.par(rf"Let $\mathbf{{r}}$ be the position of the spacecraft relative to {c}, in axes of constant direction. In the <b>two-body problem</b>, only the gravitational attraction of {c} acts on the "
          rf"spacecraft, with $GM={number(spice.gm(own.frame.centre), 3)}$ km³/s² (Curtis, eq. (2.22)):")
    T.eq(r"\ddot{\mathbf{r}}=-\frac{GM}{r^3}\,\mathbf{r}")
    if "circular" in keys:
        a, b = (BODY[q] for q in OWN.VIEWS[OWN.pair_for(own)].pair)
        T.par(rf"In the <b>circular restricted three-body problem</b> (CR3BP), {a} and {b} attract the spacecraft and move on circular orbits about their barycentre. The equations of motion are written in the "
              "synodic frame, in which both primaries are at rest. The unit of length is the distance of the primaries, and the unit of time is the time in which the frame rotates through one radian. Let "
              r"$\mu$ be the mass of the second primary divided by the total mass, and let $r_1$ and $r_2$ be the distances of the spacecraft from the two primaries (Koon et al., eqs. (2.3.8) and (2.3.9)):")
        T.lines([r"\ddot{x}-2\dot{y}&=x-\frac{(1-\mu)(x+\mu)}{r_1^3}-\frac{\mu\,(x-1+\mu)}{r_2^3}",
                 r"\ddot{y}+2\dot{x}&=y-\frac{(1-\mu)\,y}{r_1^3}-\frac{\mu\,y}{r_2^3}", r"\ddot{z}&=-\frac{(1-\mu)\,z}{r_1^3}-\frac{\mu\,z}{r_2^3}"])
        if own.source is not None and own.source.synodic:
            T.par("The states of the file are given in this frame and are used without a transformation. The time is the angle through which the two bodies have rotated in the ephemeris since the first state.")
        else:
            T.par(rf"The model is initialised at the epoch of the first state. The unit of length $L$ is the distance of the two bodies at this epoch, and the unit of time is $T=\sqrt{{L^3/GM}}$, where $GM$ "
                  rf"includes the masses of both bodies. The position of {b} in the model subsequently departs from its position in the ephemeris, because its orbit in the ephemeris is not a circle.")
    T.par(r"In the <b>ephemeris model</b>, the Sun, the Moon and the planets are point masses, and the position $\mathbf{r}_j$ of each body $j$ is taken from the JPL ephemeris DE440. Each body attracts the "
          rf"spacecraft and also {c}, which is the origin of the position vector. The acceleration of the origin is therefore subtracted (Boudad, eq. (2.16)):")
    T.eq(r"\ddot{\mathbf{r}}=-\frac{GM}{r^3}\,\mathbf{r}+\sum_j GM_j\left(\frac{\mathbf{r}_j-\mathbf{r}}{|\mathbf{r}_j-\mathbf{r}|^3}-\frac{\mathbf{r}_j}{r_j^3}\right)")
    if "nbody+j2" in keys:
        T.par(r"The oblateness of the Earth adds the following acceleration (Curtis, eq. (12.30)). Here $R$ is the equatorial radius, $J_2=1.0826\times10^{-3}$, $\hat{\mathbf{k}}$ is the unit vector along the axis "
              r"of the Earth, and $z$ is the component of $\mathbf{r}$ along $\hat{\mathbf{k}}$. The model reproduces this file more accurately with this term than without it:")
        T.eq(r"-\frac{3}{2}\,J_2\,\frac{GM\,R^2}{r^5}\left[\left(1-\frac{5z^2}{r^2}\right)\mathbf{r}+2z\,\hat{\mathbf{k}}\right]")
    T.par("Solar radiation pressure, atmospheric drag and the remaining terms of the gravity field are neglected.")
    T.par("Sources: Curtis, <i>Orbital Mechanics for Engineering Students</i>, 3rd ed. (2014), eq. (2.22)" + (" and eq. (12.30)" if "nbody+j2" in keys else "") + ". " + (
        "Koon, Lo, Marsden and Ross, <i>Dynamical Systems, the Three-Body Problem and Space Mission Design</i>, eqs. (2.3.8) and (2.3.9). " if "circular" in keys else "")
          + "Boudad, PhD thesis, Purdue University (2022), eq. (2.16).")


def own_html(r, theme="dark", refined=None):
    """`r` is the result of halo.workflows.own_trajectory_job, `refined` that of refine_trajectory_job."""
    T = Text(theme)
    own, iv = r["own"], r["intervals"]
    models, best = iv["models"], iv["best"]
    n, c = len(own), BODY[own.frame.centre]
    T.title("Comparison of a trajectory with dynamical models and detection of its manoeuvres")
    T.head("The imported trajectory")
    a, b = _date(own.et[0]), _date(own.et[-1])
    T.par(f"The file {own.name} contains {n:,} states from {a[0]} {a[1]} to {b[0]} {b[1]} UTC, a time span of {number(own.days[-1], 3)} days. In the file the states are given in the frame {own.source.name}. "
          f"They are converted to km and km/s, relative to {c}, in {own.frame.axes} axes. {' '.join(own.notes)}")
    T.head("The dynamical models")
    _equations(T, own, models)
    T.head("Differences between successive states", False)
    T.par(r"The state number $k$ of the file, $(\mathbf{r}_k,\mathbf{v}_k)$ at the epoch $t_k$, is integrated numerically with each model up to $t_{k+1}$. If the trajectory satisfies the equations of motion of "
          "the model, the result coincides with the next state of the file. The differences in position and in velocity are")
    T.eq(r"\delta\mathbf{r}=\mathbf{r}_{k+1}-\mathbf{r}^{\mathrm{model}}(t_{k+1})\,,\qquad\delta\mathbf{v}=\mathbf{v}_{k+1}-\mathbf{v}^{\mathrm{model}}(t_{k+1})")
    T.par("The significance of a position difference depends on the curvature of the trajectory over the interval, because the motion without any force is uniform and rectilinear. The following ratio is "
          "therefore used as a measure of the part of the deviation from rectilinear motion that the model does not reproduce:")
    T.eq(r"q=\frac{|\delta\mathbf{r}|}{|\mathbf{r}_{k+1}-\mathbf{r}_k-\mathbf{v}_k\,(t_{k+1}-t_k)|}")
    T.par("The ratio is 0 if the model reproduces the file exactly, and it is about 1 or larger if the units, the time scale or the central body differ from those of the file. Incorrect axes or an incorrect "
          "epoch have a smaller effect: $q$ remains small if the attraction of one body dominates, and approaches 1 near the Moon or a libration point. The median over approximately 200 segments of the file is "
          "given below. In a long file a segment contains several states, and its final state replaces the state $k+1$.")
    T.lines([rf"{_label(k)}:&\quad q={_small(m['unexplained'])}" for k, m in models.items()])
    q = models[best]["unexplained"]
    if not q < OWN.WRONG:
        T.par("<b>None of the models reproduces the trajectory.</b> The frame, the units of length or the times of the file probably differ from those selected on the left.")
    else:
        T.par(f"The smallest value is obtained with the following model: <b>{SHORT[best]}</b>." + (
            " This value is not negligible. Possible reasons are axes or a time scale that differ from those of the file, or forces that are not included in the models. The velocity changes below may have the same origin."
            if q > OWN.DOUBTFUL else ""))
    if q < OWN.WRONG:
        _burns(T, own, iv, best)
    T.head("Propagation over the whole time span", False)
    T.par(f"In this comparison only the first state is taken from the file, and each model is integrated numerically over {number(own.days[-1], 2)} days" +
          (", including the velocity changes determined above. " if iv["burns"] else ". ") + "The distance from the final state of the file is")
    rows = []
    for f in r["flights"]:
        d = f.x[-1, :3] - own.x[-1, :3]
        rows.append(rf"{_label(f.key)}:&\quad|\Delta\mathbf{{r}}|=" + (r"\text{collision with a body}" if not np.isfinite(d).all() else
                    (rf"{_root(d, 1)}={number(np.linalg.norm(d), 1)}\ \mathrm{{km}}" if np.linalg.norm(d) >= 1 else rf"{_small(np.linalg.norm(d))}\ \mathrm{{km}}")))
    T.lines(rows)
    T.par("After a close flyby the trajectories of the models diverge rapidly, because a small difference of the state before the flyby is amplified to a large one after it.")
    if refined is not None:
        _refined(T, refined)
    return T.html()


NEAR = {"hill": "Hill's problem", "circular": "the CR3BP", "elliptic": "the elliptic restricted three-body problem", "bicircular": "the bicircular problem",
        "inclined": "the elliptic, inclined four-body problem", "ephemeris": "the ephemeris model"}


def _model_equations(T, q):
    """The equations of the model of a refined trajectory, with its numbers."""
    m, own = q.model, q.own
    if q.key == "ephemeris":
        T.par("The equations of motion are those of the ephemeris model given above.")
        return
    pair = OWN.VIEWS[OWN.pair_for(own)].pair
    a, b = (BODY[c] for c in pair)
    middle = _date(0.5 * (own.et[0] + own.et[-1]))[0]
    if q.key == "circular":
        T.par("The equations of motion are those of the CR3BP given above.")
    elif q.key == "hill":
        T.par(rf"Hill's problem is the limit of the CR3BP for a small mass ratio $\mu$ in the vicinity of the smaller primary, {b}. The origin is {b}, and the unit of length is $\mu^{{1/3}}$ times the distance "
              r"of the primaries. With the distance $r$ from the origin, the equations of motion contain no parameter:")
        T.lines([r"\ddot{x}-2\dot{y}&=3x-\frac{x}{r^3}", r"\ddot{y}+2\dot{x}&=-\frac{y}{r^3}", r"\ddot{z}&=-z-\frac{z}{r^3}"])
        T.par(r"Source: Gómez, Marcote and Mondelo, <i>Dynamical Systems</i> 20 (2005) 115, eqs. (1)–(4). The larger primary lies there in the direction of positive $x$; the equations are unchanged under the "
              r"transformation $(x,y)\rightarrow(-x,-y)$.")
    elif q.key == "bicircular":
        if own is not None and OWN.pair_for(own) == "SE":
            T.par(r"In the bicircular problem, the smaller primary at $x=1-\mu$ is replaced by the Earth and the Moon, which move on circles about their barycentre at this point. Let $m_E$ and $m_M$ be their masses "
                  r"divided by the total mass of the three bodies, and let $\mathbf{r}_S$, $\mathbf{r}_E(t)$ and $\mathbf{r}_M(t)$ be the positions of the Sun, the Earth and the Moon. The equation of motion is "
                  "(Boudad, PhD thesis, Purdue University (2022), eqs. (2.8)–(2.10))")
            T.eq(r"\ddot{\mathbf{r}}+2\,\hat{\mathbf{z}}\times\dot{\mathbf{r}}=x\,\hat{\mathbf{x}}+y\,\hat{\mathbf{y}}-(1-\mu)\frac{\mathbf{r}-\mathbf{r}_S}{|\mathbf{r}-\mathbf{r}_S|^3}"
                 r"-m_E\frac{\mathbf{r}-\mathbf{r}_E}{|\mathbf{r}-\mathbf{r}_E|^3}-m_M\frac{\mathbf{r}-\mathbf{r}_M}{|\mathbf{r}-\mathbf{r}_M|^3}")
            angle, rate, body = m.theta0, m.omega_em, "the Moon"
        else:
            body = BODY[model_change.FURTHER[OWN.pair_for(own)]]
            T.par(rf"The bicircular problem adds the gravitational attraction of {body} to the CR3BP. This body moves on a circle about the barycentre of the primaries, in their orbital plane. Let $\mathbf{{g}}$ be the "
                  rf"right-hand side of the CR3BP, $m$ the mass of {body} divided by the total mass of the primaries, and $\mathbf{{r}}_4(t)$ its position. The equation of motion is (Boudad, PhD thesis, Purdue "
                  "University (2022), eqs. (2.4)–(2.6), given there for the Earth, the Moon and the Sun)")
            T.eq(r"\ddot{\mathbf{r}}+2\,\hat{\mathbf{z}}\times\dot{\mathbf{r}}=\mathbf{g}(\mathbf{r})-m\left(\frac{\mathbf{r}-\mathbf{r}_4}{|\mathbf{r}-\mathbf{r}_4|^3}+\frac{\mathbf{r}_4}{r_4^3}\right)")
            T.par("The second term in the brackets is the acceleration of the barycentre of the primaries, which is the origin of the position vector.")
            angle, rate = m.theta_s0, m.omega_s
        T.par(rf"The position of {body} is at the angle $\theta=\theta_0+\omega t$ from the $x$-axis, with $\omega={number(rate, 5)}$. The initial angle $\theta_0={number(np.degrees(angle) % 360, 2)}^\circ$ is chosen such that "
              f"the angle agrees with the ephemeris on {middle}, the middle epoch of the trajectory.")
    else:
        T.par(rf"In the elliptic problem, {a} and {b} move on Keplerian ellipses of eccentricity $e$. The unit of length is their instantaneous distance, so that both are at rest at $x=-\mu$ and $x=1-\mu$. The "
              r"independent variable is the true anomaly $\nu$, measured from the periapsis of the relative orbit, and a prime denotes the derivative with respect to $\nu$ (Szebehely, <i>Theory of Orbits</i> (1967), "
              r"Section 10.3, eq. (50'), where the larger primary is at $x=+\mu$):")
        extra = r"-m\left(\frac{\mathbf{r}-\mathbf{r}_4}{|\mathbf{r}-\mathbf{r}_4|^3}+\frac{\mathbf{r}_4}{r_4^3}\right)" if q.key == "inclined" and not m.split else ""
        T.eq(r"\mathbf{r}''+2\,\hat{\mathbf{z}}\times\mathbf{r}'=\frac{1}{1+e\cos\nu}\left[\mathbf{g}(\mathbf{r})-e\cos\nu\;z\,\hat{\mathbf{z}}" + extra + r"\right]")
        T.par(r"Here $\mathbf{g}$ is the right-hand side of the CR3BP." + (
            r" In $\mathbf{g}$, the smaller primary is replaced by the Earth and the Moon, each of which attracts the spacecraft from its own position with its own part of the mass." if q.key == "inclined" and m.split else "") +
            rf" The ellipse is that of the two-body orbit of the primaries on {middle}, the middle epoch of the trajectory: $e={number(m.e, 5)}$, and the initial true anomaly is $\nu={number(np.degrees(m.nu0) % 360, 2)}^\circ$.")
        if q.key == "inclined":
            body = BODY[m.fourth_body]
            what = rf"The Moon moves about the Earth" if m.split else rf"{body[0].upper() + body[1:]}, with the mass $m={number(m.m4, 6 if m.m4 < 1 else 0)}$ in units of the total mass of the primaries, moves about their barycentre"
            T.par(rf"{what} on a Keplerian ellipse as well. At the same epoch its eccentricity is ${number(m.e4, 5)}$, and its orbital plane is inclined by ${number(np.degrees(m.inclination), 3)}^\circ$ to that of the primaries.")
            T.par("Source of the equation in these coordinates: Carletta, Pontani and Teofilatto, <i>Aerospace</i> 9 (2022) 175, eq. (3)" + (
                "." if m.split else "; the acceleration of the barycentre of the primaries is included as in the bicircular problem."))


def _refined(T, q):
    K = len(q.times) - 1
    T.head("Refined: " + q.name, False)
    T.par(f"The refinement determines a trajectory of {NEAR[q.key]} that is as close as possible to the trajectory of the file. The distance is reduced by an iteration that starts from the file, and the result can "
          "therefore be a local minimum.")
    _model_equations(T, q)
    T.par(rf"The trajectory is divided into {K} arcs (multiple shooting). The initial state $\mathbf{{x}}_k$ and the initial time $t_k$ of each arc are free variables; only the first and the last time are fixed. Each arc is "
          r"integrated numerically with the equations of motion of the model up to $t_{k+1}$, where its final state is $\varphi(\mathbf{x}_k,t_k,t_{k+1})$. The arcs form one continuous trajectory if all defects vanish "
          "(Dei Tos and Topputo, Adv. Space Res. 59 (2017) 2117, eq. (12)):")
    T.eq(r"\mathbf{F}_k=\varphi(\mathbf{x}_k,t_k,t_{k+1})-\mathbf{x}_{k+1}=\mathbf{0}")
    if q.burns:
        T.par("At a velocity change only the position is required to be continuous, and the epoch of the change is fixed. The remaining discontinuity of the velocity is the velocity change.")
    T.par(r"Let $\mathbf{Z}$ contain all states and times, let $\mathbf{Z}_0$ be their values in the file, and let $\mathbf{D}=\partial\mathbf{F}/\partial\mathbf{Z}$ be the Jacobian matrix of the defects. The step of Newton's "
          r"method to the point closest to $\mathbf{Z}_0$ at which the linearised defects vanish is")
    T.eq(r"\delta\mathbf{Z}=(\mathbf{Z}_0-\mathbf{Z})-\mathbf{D}^{T}(\mathbf{D}\mathbf{D}^{T})^{-1}\left[\mathbf{F}+\mathbf{D}(\mathbf{Z}_0-\mathbf{Z})\right]")
    T.par(r"This step follows from the minimum-norm solution of the linearised condition $\mathbf{F}+\mathbf{D}\,\delta\mathbf{Z}=\mathbf{0}$ (Pavlak, PhD thesis, Purdue University (2013), eq. (3.12)), applied to the difference "
          r"$\delta\mathbf{Z}-(\mathbf{Z}_0-\mathbf{Z})$. The iteration begins with minimum-norm steps, in which $\mathbf{Z}_0-\mathbf{Z}$ is set to zero, until the defects vanish. The steps above then reduce the distance from "
          r"$\mathbf{Z}_0$, and each of them is followed by further minimum-norm steps.")
    T.par(f"For the states of the file the largest position defect is {number(q.before_km, 3)} km. After {len(q.history) - 1} steps it is {'below 0.01' if 1e6 * q.gap_km < 0.01 else number(1e6 * q.gap_km, 2)} mm.")
    k = int(np.nanargmax(q.km))
    T.par(f"The mean distance of the refined trajectory from the file, evaluated at the same epochs, is {number(np.nanmean(q.km), 1)} km. The largest distance is {number(q.km[k], 1)} km, on day {number(q.own.days[k], 2)}.")
    for i, (new, old) in enumerate(zip(q.burns, sorted(q.old_burns, key=lambda b: b.et)), 1):
        T.par(f"The magnitude of velocity change {i} is {number(old.size, 4)} m/s in the file and {number(new.size, 4)} m/s in the refined trajectory.")


def _burns(T, own, iv, best):
    B = iv["burns"]
    T.head("Detection of velocity changes", False)
    m = iv["models"][best]
    T.par(r"Without a manoeuvre, the change of velocity over an interval is the same in the model and in the file, apart from numerical and modelling errors. An interval is marked if $|\delta\mathbf{v}|$ is larger than "
          rf"0.02 m/s and clearly exceeds its median, which is ${_small(np.nanmedian(m['ms']) * 1e3)}$ mm/s in this file. Such a difference indicates a manoeuvre or a force that is not included in the model.")
    if not B:
        T.par("No velocity change is detected in this file.")
        return
    T.par(r"The epoch $t_b$ of a velocity change is determined by integrating the state before it forwards and the state after it backwards. For an impulsive manoeuvre the two arcs intersect at $t_b$, and the difference of "
          r"their velocities at this epoch is $\Delta\mathbf{v}$:")
    T.eq(r"\mathbf{r}^{\rightarrow}(t_b)=\mathbf{r}^{\leftarrow}(t_b)\,,\qquad\Delta\mathbf{v}=\mathbf{v}^{\leftarrow}(t_b)-\mathbf{v}^{\rightarrow}(t_b)")
    for i, b in enumerate(B[:5], 1):
        d = _date(b.et)
        how = ("The file contains two states at this epoch." if b.gap_km == 0.0 else f"The distance between the two arcs at this epoch is {_plain(1e3 * b.gap_km)} m." if np.isfinite(b.gap_km) else
               f"The change extends over {b.last - b.first} intervals, which indicates a finite burn or a force that is not included in the model. The value given is the sum over these intervals.")
        T.par(f"<b>{i}.</b> The epoch is {d[0]} {d[1]} UTC, day {number((b.et - own.et[0]) / 86400, 4)}, between the states {b.first + 1} and {b.last + 1}. {how}")
        T.eq(rf"\Delta\mathbf{{v}}={numbers(b.dv, 4)}\ \mathrm{{m/s}}")
        T.eq(rf"|\Delta\mathbf{{v}}|={_root(b.dv, 4)}={number(b.size, 4)}\ \mathrm{{m/s}}")
    if len(B) > 5:
        T.par(f"The remaining {len(B) - 5} velocity changes are shown in the plot of the tab Halo's models.")


def _plain(v):
    return f"{v:,.3f}" if v >= 1e-3 else "less than 0.001"


def point_html(own, et, view, theme="dark"):
    """One state of the file transformed to another frame, with every step."""
    k = int(np.argmin(np.abs(own.et - et)))
    d = _date(own.et[k])
    return date_html(synodic.conversion(own.x[k], own.et[k], own.frame, OWN.VIEWS[view]), d[0], theme, d[1])
