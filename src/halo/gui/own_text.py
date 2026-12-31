"""How a trajectory from a file is compared with Halo's models: the equations, then the numbers of the file."""
from __future__ import annotations

import numpy as np

from .. import model_change, spice, synodic
from .. import own_trajectory as OWN
from .frames_text import BODY, Text, date_html, number, numbers, power

SHORT = {"two": "two bodies", "circular": "circular three-body problem", "nbody": "Sun, Moon and planets", "nbody+j2": "Sun, Moon, planets and J₂"}


def _small(v, digits=3):
    if not np.isfinite(v):
        return r"\infty\ \text{(the model ends in a body)}"
    return number(v, digits) if 10.0**-digits <= abs(v) < 1e7 or v == 0 else power(v, 2)


def _root(v, digits):
    return r"\sqrt{" + "+".join(f"({number(q, digits)})^2" for q in v) + "}"


def _date(et):
    d = spice.et2utc(float(et), "ISOC", 0)
    return d[:10], d[11:19]


def _equations(T, own, keys):
    c = BODY[own.frame.centre]
    T.par(rf"$\mathbf{{r}}$ is the position relative to {c}. With <b>two bodies</b> only {c} attracts the spacecraft, with $GM={number(spice.gm(own.frame.centre), 3)}$ km³/s²:")
    T.eq(r"\ddot{\mathbf{r}}=-\frac{GM}{r^3}\,\mathbf{r}")
    if "circular" in keys:
        a, b = (BODY[q] for q in OWN.VIEWS[OWN.pair_for(own)].pair)
        T.par(rf"In the <b>circular three-body problem</b> {a} and {b} attract it and go round each other on circles. In the axes that turn with them, in units of their distance and "
              r"of the time in which they turn by one radian, with $\mu$ the part of the mass that is in the second body and $r_1$, $r_2$ the distances from the two,")
        T.lines([r"\ddot{x}-2\dot{y}&=x-\frac{(1-\mu)(x+\mu)}{r_1^3}-\frac{\mu\,(x-1+\mu)}{r_2^3}",
                 r"\ddot{y}+2\dot{x}&=y-\frac{(1-\mu)\,y}{r_1^3}-\frac{\mu\,y}{r_2^3}", r"\ddot{z}&=-\frac{(1-\mu)\,z}{r_1^3}-\frac{\mu\,z}{r_2^3}"])
        if own.source is not None and own.source.synodic:
            T.par("The file is in this frame, so its numbers go into the equations unchanged. The time is the angle by which the two bodies have turned since the first state.")
        else:
            T.par(rf"The circle starts on the date: $L$ is the distance of the two bodies at the first state and $T=\sqrt{{L^3/GM}}$, with the masses of both. After that {b} "
                  "moves away slowly from its place in the model, because its real orbit is not a circle.")
    T.par(r"With <b>the Sun, the Moon and the planets</b>, each body $j$ is at the place $\mathbf{r}_j$ that JPL's ephemeris DE440 gives for the date. It attracts the spacecraft, and it "
          rf"also attracts {c}, from which the position is measured. This second part is subtracted:")
    T.eq(r"\ddot{\mathbf{r}}=-\frac{GM}{r^3}\,\mathbf{r}+\sum_j GM_j\left(\frac{\mathbf{r}_j-\mathbf{r}}{|\mathbf{r}_j-\mathbf{r}|^3}-\frac{\mathbf{r}_j}{r_j^3}\right)")
    if "nbody+j2" in keys:
        T.par(r"The oblateness of the Earth adds the following, with the radius $R$ of its equator, $J_2=1.0826\times10^{-3}$ and $\hat{\mathbf{k}}$ along its axis. The file follows "
              "the model better with this term than without it:")
        T.eq(r"-\frac{3}{2}\,J_2\,\frac{GM\,R^2}{r^5}\left[\left(1-\frac{5z^2}{r^2}\right)\mathbf{r}+2z\,\hat{\mathbf{k}}\right]")
    T.par("Sunlight pressure, the atmosphere and the finer shape of the gravity field are left out.")


def own_html(r, theme="dark", refined=None):
    """`r` is the result of halo.workflows.own_trajectory_job, `refined` that of refine_trajectory_job."""
    T = Text(theme)
    own, iv = r["own"], r["intervals"]
    models, best = iv["models"], iv["best"]
    n, c = len(own), BODY[own.frame.centre]
    T.title("Which model does the file follow, and where does it burn?")
    T.head("What Halo has read")
    a, b = _date(own.et[0]), _date(own.et[-1])
    T.par(f"{own.name}: {n:,} states from {a[0]} {a[1]} to {b[0]} {b[1]} UTC, {number(own.days[-1], 3)} days. In the file they are in the frame {own.source.name}. "
          f"Halo keeps them in km and km/s, relative to {c}, in {own.frame.axes} axes. {' '.join(own.notes)}")
    T.head("The models")
    _equations(T, own, models)
    T.head("From one point to the next", False)
    T.par(r"The state number $k$ of the file, $(\mathbf{r}_k,\mathbf{v}_k)$ at $t_k$, is flown with a model up to $t_{k+1}$. If the file obeys the model, it arrives at the next state of the "
          "file. What is left over is")
    T.eq(r"\delta\mathbf{r}=\mathbf{r}_{k+1}-\mathbf{r}^{\mathrm{model}}(t_{k+1})\,,\qquad\delta\mathbf{v}=\mathbf{v}_{k+1}-\mathbf{v}^{\mathrm{model}}(t_{k+1})")
    T.par("Whether this is small depends on how much the path bends on the way. Without any force the spacecraft would go straight on. The part of the bending that the model does "
          "not explain is therefore")
    T.eq(r"q=\frac{|\delta\mathbf{r}|}{|\mathbf{r}_{k+1}-\mathbf{r}_k-\mathbf{v}_k\,(t_{k+1}-t_k)|}")
    T.par("It is 0 for the right model, and about 1 or more if the units, the scale of the time or the central body are not what the file says. Wrong axes or a wrong date show less: next to one dominant body $q$ stays small, near the Moon or a Lagrange point it comes close to 1. The middle value over some 200 pieces of the file (in a long file a piece spans several states, and its end takes the place of $k+1$):")
    T.lines([rf"\text{{{SHORT[k]}}}:&\quad q={_small(m['unexplained'])}" for k, m in models.items()])
    q = models[best]["unexplained"]
    if not q < OWN.WRONG:
        T.par("<b>No model explains the path.</b> The frame, the units of length or the times are probably not what is chosen on the left.")
    else:
        T.par(f"The smallest one belongs to: <b>{SHORT[best]}</b>." + (
            " It is not very small. Axes or a time scale that are not those of the file, or forces that are not in the models, could be the reason; the velocity changes below may come from there."
            if q > OWN.DOUBTFUL else ""))
    if q < OWN.WRONG:
        _burns(T, own, iv, best)
    T.head("The whole flight", False)
    T.par(f"Now only the first state is taken from the file, and each model flies on its own for {number(own.days[-1], 2)} days" +
          (", with the velocity changes found above. " if iv["burns"] else ". ") + "The distance from the last state of the file is")
    rows = []
    for f in r["flights"]:
        d = f.x[-1, :3] - own.x[-1, :3]
        rows.append(rf"\text{{{SHORT[f.key]}}}:&\quad|\Delta\mathbf{{r}}|=" + (r"\text{the model ends in a body}" if not np.isfinite(d).all() else
                    (rf"{_root(d, 1)}={number(np.linalg.norm(d), 1)}\ \mathrm{{km}}" if np.linalg.norm(d) >= 1 else rf"{_small(np.linalg.norm(d))}\ \mathrm{{km}}")))
    T.lines(rows)
    T.par("After a close flyby all models come apart quickly, because a small difference before it becomes a large one after it.")
    if refined is not None:
        _refined(T, refined)
    return T.html()


NEAR = {"hill": "Hill's problem", "circular": "the circular problem", "elliptic": "the elliptic problem", "bicircular": "the bicircular problem",
        "inclined": "this four-body problem", "ephemeris": "the ephemeris model"}


def _model_equations(T, q):
    """The equations of the model of a refined trajectory, with its numbers."""
    m, own = q.model, q.own
    if q.key == "ephemeris":
        T.par("The equations are those of the Sun, the Moon and the planets above.")
        return
    pair = OWN.VIEWS[OWN.pair_for(own)].pair
    a, b = (BODY[c] for c in pair)
    middle = _date(0.5 * (own.et[0] + own.et[-1]))[0]
    if q.key == "circular":
        T.par("The equations are those of the circular three-body problem above.")
    elif q.key == "hill":
        T.par(rf"Hill's problem is the circular problem close to {b}, when its part $\mu$ of the mass is very small. The origin is {b}, and the unit of length is $\mu^{{1/3}}$ times the distance of the two "
              r"bodies. With $r$ the distance from the origin, no parameter is left:")
        T.lines([r"\ddot{x}-2\dot{y}&=3x-\frac{x}{r^3}", r"\ddot{y}+2\dot{x}&=-\frac{y}{r^3}", r"\ddot{z}&=-z-\frac{z}{r^3}"])
        T.par("Source: Gómez, Marcote and Mondelo, <i>Dynamical Systems</i> 20 (2005) 115, eqs. (1)–(4).")
    elif q.key == "bicircular":
        if own is not None and OWN.pair_for(own) == "SE":
            T.par(r"The bicircular problem puts the Earth and the Moon in the place of the second body. They go round their common centre of mass, at $x=1-\mu$, on circles. With $m_E$, $m_M$ their parts "
                  r"of the mass and $\mathbf{r}_S$, $\mathbf{r}_E(t)$, $\mathbf{r}_M(t)$ the places of the three bodies,")
            T.eq(r"\ddot{\mathbf{r}}+2\,\hat{\mathbf{z}}\times\dot{\mathbf{r}}=x\,\hat{\mathbf{x}}+y\,\hat{\mathbf{y}}-(1-\mu)\frac{\mathbf{r}-\mathbf{r}_S}{|\mathbf{r}-\mathbf{r}_S|^3}"
                 r"-m_E\frac{\mathbf{r}-\mathbf{r}_E}{|\mathbf{r}-\mathbf{r}_E|^3}-m_M\frac{\mathbf{r}-\mathbf{r}_M}{|\mathbf{r}-\mathbf{r}_M|^3}")
            angle, rate, body = m.theta0, m.omega_em, "the Moon"
        else:
            body = BODY[model_change.FURTHER[OWN.pair_for(own)]]
            T.par(rf"The bicircular problem adds {body} to the circular problem. It goes round the centre of mass of the other two on a circle in their plane. With $\mathbf{{g}}$ the right side of the "
                  rf"circular problem, $m$ the mass of {body} in units of that of the two and $\mathbf{{r}}_4(t)$ its place,")
            T.eq(r"\ddot{\mathbf{r}}+2\,\hat{\mathbf{z}}\times\dot{\mathbf{r}}=\mathbf{g}(\mathbf{r})-m\left(\frac{\mathbf{r}-\mathbf{r}_4}{|\mathbf{r}-\mathbf{r}_4|^3}+\frac{\mathbf{r}_4}{r_4^3}\right)")
            T.par("The second part in the brackets is the attraction of the centre of mass, from which the position is measured.")
            angle, rate = m.theta_s0, m.omega_s
        T.par(rf"{body[0].upper() + body[1:]} is at the angle $\theta=\theta_0+\omega t$, with $\omega={number(rate, 5)}$. The angle $\theta_0={number(np.degrees(angle) % 360, 2)}^\circ$ puts it where it is on {middle}, "
              "in the middle of the flight.")
    else:
        T.par(rf"{a[0].upper() + a[1:]} and {b} are on ellipses of eccentricity $e$. The unit of length is their distance of the moment, so they stand still at $x=-\mu$ and $x=1-\mu$. In place of "
              r"the time there is the true anomaly $\nu$, the angle from the point where they are closest. A prime is the derivative with respect to $\nu$:")
        extra = r"-m\left(\frac{\mathbf{r}-\mathbf{r}_4}{|\mathbf{r}-\mathbf{r}_4|^3}+\frac{\mathbf{r}_4}{r_4^3}\right)" if q.key == "inclined" and not m.split else ""
        T.eq(r"\mathbf{r}''+2\,\hat{\mathbf{z}}\times\mathbf{r}'=\frac{1}{1+e\cos\nu}\left[\mathbf{g}(\mathbf{r})-e\cos\nu\;z\,\hat{\mathbf{z}}" + extra + r"\right]")
        T.par(r"$\mathbf{g}$ is the right side of the circular problem." + (
            r" In it, the Earth and the Moon take the place of the second body: each attracts with its own part of the mass, from its own place." if q.key == "inclined" and m.split else "") +
            rf" The ellipse is the one on which the two bodies are on {middle}, in the middle of the flight: $e={number(m.e, 5)}$, and at the start $\nu={number(np.degrees(m.nu0) % 360, 2)}^\circ$.")
        if q.key == "inclined":
            body = BODY[m.fourth_body]
            what = rf"The Moon goes round the Earth" if m.split else rf"{body[0].upper() + body[1:]}, with $m={number(m.m4, 6 if m.m4 < 1 else 0)}$ in units of the mass of the other two, goes round their centre of mass"
            T.par(rf"{what} on an ellipse as well. On the same date its eccentricity is ${number(m.e4, 5)}$, and its plane is inclined by ${number(np.degrees(m.inclination), 3)}^\circ$ to the plane of the other two.")
            T.par("Source of the equation in these axes: Carletta, Pontani and Teofilatto, <i>Aerospace</i> 9 (2022) 175, eq. (3)" + (
                "." if m.split else "; the attraction of the centre of mass is as in the bicircular problem."))


def _refined(T, q):
    K = len(q.times) - 1
    T.head("Refined: " + q.name, False)
    T.par(f"Among the trajectories of {NEAR[q.key]}, Halo looks for the one that is nearest to that of the file.")
    _model_equations(T, q)
    T.par(rf"The flight is cut into {K} arcs. The state $\mathbf{{x}}_k$ at the start of each arc and the time $t_k$ at which it starts are free. An arc is flown with the equations of the model up to $t_{{k+1}}$, "
          r"where it arrives at $\varphi(\mathbf{x}_k,t_k,t_{k+1})$. The arcs are one trajectory when all gaps are zero:")
    T.eq(r"\mathbf{F}_k=\varphi(\mathbf{x}_k,t_k,t_{k+1})-\mathbf{x}_{k+1}=\mathbf{0}")
    if q.burns:
        T.par("At a velocity change only the positions have to meet, and its time is not changed. What is left between the velocities is its size.")
    T.par(r"All states and times together are $\mathbf{Z}$, and those of the file $\mathbf{Z}_0$. With $\mathbf{D}=\partial\mathbf{F}/\partial\mathbf{Z}$, one step of Newton's method goes to the point nearest to "
          r"$\mathbf{Z}_0$ at which the linearised gaps are zero:")
    T.eq(r"\delta\mathbf{Z}=(\mathbf{Z}_0-\mathbf{Z})-\mathbf{D}^{T}(\mathbf{D}\mathbf{D}^{T})^{-1}\left[\mathbf{F}+\mathbf{D}(\mathbf{Z}_0-\mathbf{Z})\right]")
    T.par(f"With the states of the file the largest gap is {number(q.before_km, 3)} km. After {len(q.history) - 1} steps it is {'below 0.01' if 1e6 * q.gap_km < 0.01 else number(1e6 * q.gap_km, 2)} mm.")
    k = int(np.nanargmax(q.km))
    T.par(f"The new trajectory is {number(np.nanmean(q.km), 1)} km from the file on average, comparing the same moments. The largest distance is {number(q.km[k], 1)} km, on day {number(q.own.days[k], 2)}.")
    for i, (new, old) in enumerate(zip(q.burns, sorted(q.old_burns, key=lambda b: b.et)), 1):
        T.par(f"Velocity change {i}: {number(old.size, 4)} m/s in the file, {number(new.size, 4)} m/s here.")


def _burns(T, own, iv, best):
    B = iv["burns"]
    T.head("Velocity changes", False)
    m = iv["models"][best]
    T.par(rf"Gravity changes the velocity by the same amount in the model and in the file. Where $|\delta\mathbf{{v}}|$ stands out from its middle value, {_small(np.nanmedian(m['ms']) * 1e3)} mm/s in this file, and is larger than 0.02 m/s, "
          "something else has acted: an engine, or a force that is not in the model.")
    if not B:
        T.par("Halo finds no such place in this file.")
        return
    T.par(r"To find the moment $t_b$, the state before is flown forwards and the state after it backwards. The two paths meet where the engine fired, and there the velocities differ by "
          r"$\Delta\mathbf{v}$:")
    T.eq(r"\mathbf{r}^{\rightarrow}(t_b)=\mathbf{r}^{\leftarrow}(t_b)\,,\qquad\Delta\mathbf{v}=\mathbf{v}^{\leftarrow}(t_b)-\mathbf{v}^{\rightarrow}(t_b)")
    for i, b in enumerate(B[:5], 1):
        d = _date(b.et)
        how = ("The file has two states at this moment." if b.gap_km == 0.0 else f"The two paths pass {_plain(1e3 * b.gap_km)} m from each other there." if np.isfinite(b.gap_km) else
               f"It is spread over {b.last - b.first} intervals: a long burn, or a force that is not in the model. This is its sum.")
        T.par(f"<b>{i}.</b> {d[0]} {d[1]} UTC, day {number((b.et - own.et[0]) / 86400, 4)}, between the states {b.first + 1} and {b.last + 1}. {how}")
        T.eq(rf"\Delta\mathbf{{v}}={numbers(b.dv, 4)}\ \mathrm{{m/s}}")
        T.eq(rf"|\Delta\mathbf{{v}}|={_root(b.dv, 4)}={number(b.size, 4)}\ \mathrm{{m/s}}")
    if len(B) > 5:
        T.par(f"{len(B) - 5} more are in the plot of the tab Halo's models.")


def _plain(v):
    return f"{v:,.3f}" if v >= 1e-3 else "less than 0.001"


def point_html(own, et, view, theme="dark"):
    """One state of the file taken to another frame, with every step."""
    k = int(np.argmin(np.abs(own.et - et)))
    d = _date(own.et[k])
    return date_html(synodic.conversion(own.x[k], own.et[k], own.frame, OWN.VIEWS[view]), d[0], theme, d[1])
