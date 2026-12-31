"""The text of the lesson on gravity assists: eight steps, in symbols and with the numbers of halo.flyby_steps.build."""
from __future__ import annotations

import numpy as np

from .. import constants as C
from .frames_text import Text, _paren, dot, number, numbers, power

STEPS = ("The velocity seen from the planet", "The path past the planet", "How far it turns", "Where to aim: the B-plane", "How close is allowed",
         "Which way it turns", "Back to the Sun", "The next meeting")
SOURCES = ("Kizner, Planetary and Space Science 7 (1961), pages 125 to 131, for the B-plane. Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), section 8.9, for the flyby. "
           "Strange and Longuski, Journal of Spacecraft and Rockets 39 (2002), pages 9 to 16, for the graph of Tisserand's parameter.")
NAME = {"EARTH": "the Earth", "VENUS": "Venus", "MARS": "Mars", "JUPITER": "Jupiter", "SATURN": "Saturn", "MERCURY": "Mercury", "URANUS": "Uranus",
        "NEPTUNE": "Neptune"}
V_IN, V_OUT, V_P = (rf"\mathbf{{V}}_{{\mathrm{{{q}}}}}" for q in ("in", "out", "P"))
VI, VO, VINF = r"\mathbf{v}_{\infty}^{-}", r"\mathbf{v}_{\infty}^{+}", r"v_{\infty}"
KMS = r"\ \mathrm{km/s}"


def _km(v, d=0):
    return f"{v:,.{d}f}".replace(",", r"{,}")


def _big(name):
    return name[0].upper() + name[1:]


def _au(a):
    return number(a / C.AU, 3 if abs(a) < 30 * C.AU else 1)


def _velocity(T, b):
    p = NAME[b["planet"]]
    T.par(rf"{_big(p)} goes round the Sun with the velocity ${V_P}$. The spacecraft arrives on its own orbit with the velocity ${V_IN}$. Both are seen from the Sun, in ecliptic axes:")
    T.eq(rf"{V_P}={numbers(b['v_planet'], 3)}{KMS}\,,\qquad{V_IN}={numbers(b['V_in'], 3)}{KMS}")
    T.par(rf"What matters for the flyby is the velocity <b>seen from the planet</b>, the difference of the two. It is called ${VI}$, because it is the velocity far away, before the "
          "planet begins to pull:")
    T.eq(rf"{VI}={V_IN}-{V_P}={numbers(b['vinf_in'], 3)}{KMS}")
    x, y, z = b["vinf_in"]
    T.eq(rf"{VINF}=|{VI}|=\sqrt{{{'+'.join(('(' + number(q, 3) + ')' if q < 0 else number(q, 3)) + '^2' for q in (x, y, z))}}}={number(b['vinf'], 3)}{KMS}")
    T.par("The picture shows the orbits about the Sun and the three velocities at the place of the meeting. They form a triangle.")
    T.head("Patched conics")
    T.par("The method cuts the trajectory in two: near the planet only its gravity counts, far from it only that of the Sun. The border is the sphere of "
          "influence. Its radius is about")
    m = b["mu"] / C.GM["SUN"]
    r = np.linalg.norm(b["r_planet"])
    T.eq(rf"r_{{\mathrm{{SOI}}}}=r\left(\frac{{\mu_{{\mathrm{{P}}}}}}{{\mu_{{\odot}}}}\right)^{{2/5}}={power(r, 3)}\cdot({power(m, 3)})^{{2/5}}={power(r * m**0.4, 2)}\ \mathrm{{km}}")
    T.par(f"This is small on the scale of the orbit, only {100 * m**0.4:.2g} % of the distance to the Sun. The flyby can therefore be treated as a jump of the velocity at one point.")


def _path(T, b):
    p = NAME[b["planet"]]
    T.par(rf"Near the planet the spacecraft moves on a conic about it, with $\mu={_km(b['mu'], 1)}\ \mathrm{{km^3/s^2}}$. Far away the potential energy is zero, so the energy is that of ${VINF}$:")
    T.eq(rf"\varepsilon=\frac{{v^2}}{{2}}-\frac{{\mu}}{{r}}=\frac{{{VINF}^2}}{{2}}={number(b['vinf']**2 / 2, 3)}\ \mathrm{{km^2/s^2}}>0")
    T.par("The energy is positive: the planet cannot catch the spacecraft, and the path is a hyperbola. From the energy follow the semi-major axis, which is negative for a "
          "hyperbola, and the speed at any distance:")
    T.eq(rf"a=-\frac{{\mu}}{{{VINF}^2}}=-\frac{{{_km(b['mu'], 1)}}}{{{number(b['vinf'], 3)}^2}}={_km(b['a'], 1)}\ \mathrm{{km}}\,,\qquad v=\sqrt{{{VINF}^2+\frac{{2\mu}}{{r}}}}")
    T.par(rf"The closest point is chosen by the designer. Here it is {b['altitude']:,.0f} km above {p}, which has a radius of {b['R']:,.1f} km:")
    T.eq(rf"r_p=R+h={_km(b['R'], 1)}+{_km(b['altitude'], 1)}={_km(b['rp'], 1)}\ \mathrm{{km}}")
    T.head("Eccentricity and largest speed", False)
    T.par("At the closest point $r_p=a(1-e)$. Solved for the eccentricity:")
    T.eq(rf"e=1-\frac{{r_p}}{{a}}=1+\frac{{r_p\,{VINF}^2}}{{\mu}}=1+\frac{{{_km(b['rp'], 1)}\cdot{number(b['vinf'], 3)}^2}}{{{_km(b['mu'], 1)}}}={number(b['e'], 5)}")
    T.par("The spacecraft is fastest there:")
    T.eq(rf"v_p=\sqrt{{{number(b['vinf'], 3)}^2+\frac{{2\cdot{_km(b['mu'], 1)}}}{{{_km(b['rp'], 1)}}}}}={number(b['vp'], 3)}{KMS}")
    T.par(rf"What it gained on the way in it loses on the way out. Far away the speed is ${VINF}$ again. The plot shows this. <b>Seen from the planet, a flyby does not change the "
          "speed, only the direction.</b>")


def _turn(T, b):
    d = np.degrees(b["turn"])
    T.head("How long is the turn", False)
    T.eq(rf"\sin\frac{{\delta}}{{2}}=\frac{{1}}{{e}}=\frac{{1}}{{1+r_p\,{VINF}^2/\mu}}\qquad\Rightarrow\qquad\delta=2\arcsin\frac{{1}}{{{number(b['e'], 5)}}}={number(d, 2)}^\circ")
    T.par(rf"<ul style='margin:0;'><li>Closer turns more: $r_p$ small.</li><li>Slower turns more: ${VINF}$ small. A fast spacecraft is hardly turned.</li>"
          r"<li>A heavy planet turns more: $\mu$ large.</li></ul>")
    T.par("The plot shows the turn for other altitudes at the same speed of arrival. The marker is this flyby.")
    T.head("Where this formula comes from")
    T.par(r"Both ends of a hyperbola approach straight lines, the asymptotes. On the conic $r=p/(1+e\cos\nu)$ the distance becomes infinite where $1+e\cos\nu=0$:")
    nu = np.degrees(np.arccos(-1 / b["e"]))
    T.eq(rf"\cos\nu_\infty=-\frac{{1}}{{e}}\qquad\Rightarrow\qquad\nu_\infty={number(nu, 2)}^\circ")
    T.par(r"The angle $\nu$ is counted from the closest point. From one asymptote to the other the <i>position</i> turns by $2\nu_\infty$. Without gravity it would turn by "
          r"$180^\circ$, on a straight line. The rest is the turn of the <i>velocity</i>:")
    T.eq(rf"\delta=2\nu_\infty-180^\circ\qquad\Rightarrow\qquad\sin\frac{{\delta}}{{2}}=-\cos\nu_\infty=\frac{{1}}{{e}}")
    T.eq(rf"\delta=2\arcsin\frac{{1}}{{e}}=2\arcsin\frac{{1}}{{{number(b['e'], 5)}}}={number(d, 2)}^\circ")
    T.head("The same turn with an engine", False)
    T.par(rf"The turn costs no propellant. To turn the velocity by the same angle with an engine far from the planet would take")
    dv = 2 * b["vinf"] / b["e"]
    T.eq(rf"|\Delta\mathbf{{v}}|=2\,{VINF}\sin\frac{{\delta}}{{2}}=\frac{{2\,{VINF}}}{{e}}=\frac{{2\cdot{number(b['vinf'], 3)}}}{{{number(b['e'], 5)}}}={number(dv, 3)}{KMS}")


def _bplane(T, b):
    T.par(rf"Months before the flyby the spacecraft is on its way in, almost exactly along the incoming asymptote. A tiny burn moves this line sideways. So the question is: <b>where "
          "should the line pass the planet?</b> For this one uses a plane through the centre of the planet, perpendicular to the line: the <b>B-plane</b>. It is like a target with "
          "the planet in the middle.")
    T.head("The axes of the plane")
    T.par("Three axes of length 1 are needed. The first is the direction of arrival:")
    T.eq(rf"\hat{{\mathbf{{S}}}}=\frac{{{VI}}}{{{VINF}}}={numbers(b['S'], 5)}")
    T.par(r"The other two lie in the plane. They need a reference direction. Halo takes the pole of the ecliptic, $\hat{\mathbf{k}}=(0,0,1)$; other programs may take the pole of the "
          r"planet, so always say which. $\hat{\mathbf{T}}$ is perpendicular to it and therefore parallel to the ecliptic; $\hat{\mathbf{R}}$ completes the set and points roughly south:")
    T.eq(rf"\hat{{\mathbf{{T}}}}=\frac{{\hat{{\mathbf{{S}}}}\times\hat{{\mathbf{{k}}}}}}{{|\hat{{\mathbf{{S}}}}\times\hat{{\mathbf{{k}}}}|}}={numbers(b['T'], 5)}\,,\qquad"
         rf"\hat{{\mathbf{{R}}}}=\hat{{\mathbf{{S}}}}\times\hat{{\mathbf{{T}}}}={numbers(b['Rh'], 5)}")
    T.head("The vector B", False)
    T.par(r"The vector $\mathbf{B}$ goes from the centre of the planet to the point where the asymptote crosses this plane. Its length is the distance at which the spacecraft would "
          r"pass if there were no gravity. It follows from the angular momentum, which is the same far away and at the closest point:")
    T.eq(rf"|\mathbf{{B}}|\,{VINF}=r_p\,v_p\qquad\Rightarrow\qquad|\mathbf{{B}}|=\frac{{r_p\,v_p}}{{{VINF}}}=\frac{{{_km(b['rp'], 1)}\cdot{number(b['vp'], 3)}}}{{{number(b['vinf'], 3)}}}"
         rf"={_km(b['b'], 0)}\ \mathrm{{km}}")
    th = np.degrees(b["theta"]) % 360
    T.par(rf"Its direction is the angle $\theta$ from $\hat{{\mathbf{{T}}}}$ towards $\hat{{\mathbf{{R}}}}$, here ${number(th, 1)}^\circ$. The two numbers given to the navigators are the "
          "components:")
    T.lines([rf"\mathbf{{B}}\cdot\hat{{\mathbf{{T}}}}&=|\mathbf{{B}}|\cos\theta={_km(b['b'], 0)}\cdot{_paren(number(np.cos(b['theta']), 5))}={_km(b['b'] * np.cos(b['theta']), 0)}\ \mathrm{{km}}",
             rf"\mathbf{{B}}\cdot\hat{{\mathbf{{R}}}}&=|\mathbf{{B}}|\sin\theta={_km(b['b'], 0)}\cdot{_paren(number(np.sin(b['theta']), 5))}={_km(b['b'] * np.sin(b['theta']), 0)}\ \mathrm{{km}}"])
    T.par("The plot is the B-plane, seen along the direction of flight. <b>Click in it to aim somewhere else</b>: all the numbers of the lesson change with it.")


def _close(T, b):
    p = NAME[b["planet"]]
    T.par(rf"Gravity bends the path inwards, so the spacecraft passes closer than $|\mathbf{{B}}|$. With $v_p^2={VINF}^2+2\mu/r_p$ the relation of the last step becomes")
    T.eq(rf"|\mathbf{{B}}|^2=r_p^2+\frac{{2\mu\,r_p}}{{{VINF}^2}}\qquad\Rightarrow\qquad r_p=\sqrt{{\frac{{\mu^2}}{{{VINF}^4}}+|\mathbf{{B}}|^2}}-\frac{{\mu}}{{{VINF}^2}}")
    T.par(rf"If the closest point is at the surface, $r_p=R$, the spacecraft just touches the planet. This is the <b>impact radius</b>:")
    T.eq(rf"B_{{\mathrm{{impact}}}}=R\sqrt{{1+\frac{{2\mu}}{{R\,{VINF}^2}}}}={_km(b['R'], 1)}\cdot{number(b['b_impact'] / b['R'], 4)}={_km(b['b_impact'], 0)}\ \mathrm{{km}}")
    T.par(f"Every line that crosses the plane inside this circle ends on {p}. The planet is a target {b['b_impact'] / b['R']:.2f} times as wide as it looks. A real flyby also needs a "
          f"margin for the atmosphere and for errors of navigation. With {b['r_min'] - b['R']:,.0f} km as the lowest altitude:")
    T.eq(rf"r_{{\min}}={_km(b['r_min'], 0)}\ \mathrm{{km}}\qquad\Rightarrow\qquad B_{{\min}}={_km(b['b_min'], 0)}\ \mathrm{{km}}\,,\qquad\delta_{{\max}}={number(np.degrees(b['turn_max']), 1)}^\circ")
    if b["rp"] < b["r_min"]:
        T.par("<b>This flyby is below that limit.</b>")
    T.head("What does an error cost?")
    T.par(rf"Suppose that the spacecraft crosses the B-plane 1 km too far out. From the derivative of the relation above, the closest point moves by")
    T.eq(rf"\frac{{dr_p}}{{d|\mathbf{{B}}|}}=\frac{{|\mathbf{{B}}|}}{{r_p+\mu/{VINF}^2}}=\frac{{{_km(b['b'], 0)}}}{{{_km(b['rp'], 0)}+{_km(-b['a'], 0)}}}={number(b['drp_db'], 3)}\ \mathrm{{km\ per\ km}}")
    T.par(rf"and with $\sin(\delta/2)=1/e$ the velocity of departure turns by a slightly different angle:")
    T.eq(rf"\frac{{d\delta}}{{d|\mathbf{{B}}|}}=-\frac{{2}}{{e\sqrt{{e^2-1}}}}\,\frac{{{VINF}^2}}{{\mu}}\,\frac{{dr_p}}{{d|\mathbf{{B}}|}}\,,\qquad"
         rf"{VINF}\left|\frac{{d\delta}}{{d|\mathbf{{B}}|}}\right|={number(1e3 * b['dv_db'], 3)}\ \mathrm{{m/s\ per\ km}}")
    T.par("This is the burn needed after the flyby for each kilometre of error before it. A flyby multiplies errors, which is why the aim is corrected several times on the way in.")


def _way(T, b):
    d = b["turn"]
    T.par(r"The distance $|\mathbf{B}|$ sets how far the velocity turns. The direction of $\mathbf{B}$ sets <b>which way</b>. The planet pulls towards itself, so the velocity turns away "
          r"from the side on which the spacecraft passes, away from $\hat{\mathbf{B}}$:")
    T.eq(rf"{VO}={VINF}\,(\cos\delta\ \hat{{\mathbf{{S}}}}-\sin\delta\ \hat{{\mathbf{{B}}}})\,,\qquad\hat{{\mathbf{{B}}}}=\cos\theta\ \hat{{\mathbf{{T}}}}+\sin\theta\ \hat{{\mathbf{{R}}}}={numbers(b['Bh'], 5)}")
    T.eq(rf"{VO}={number(b['vinf'], 3)}\cdot\cos{number(np.degrees(d), 2)}^\circ\,{numbers(b['S'], 5)}-{number(b['vinf'], 3)}\cdot\sin{number(np.degrees(d), 2)}^\circ\,"
         rf"{numbers(b['Bh'], 5)}={numbers(b['vinf_out'], 3)}{KMS}")
    T.par(rf"Its length is {number(np.linalg.norm(b['vinf_out']), 3)} km/s, as before. Turn $\theta$ through $360^\circ$ and the tip of ${VO}$ draws a circle: all directions that make the angle "
          r"$\delta$ with the direction of arrival. The picture shows the paths that lead to them.")
    T.head("In front of the planet or behind it?", False)
    T.par("The change of the energy about the Sun is, as the next step shows,")
    T.eq(rf"\Delta E={V_P}\cdot\left({VO}-{VI}\right)={VINF}\left[(\cos\delta-1)\ {V_P}\cdot\hat{{\mathbf{{S}}}}-\sin\delta\ {V_P}\cdot\hat{{\mathbf{{B}}}}\right]")
    dE = float(b["v_planet"] @ (b["vinf_out"] - b["vinf_in"]))
    T.par(rf"Only the last term depends on $\theta$. It is positive if $\mathbf{{B}}$ points against the motion of the planet. The sign of the whole change follows from the closest point: ${VO}-{VI}$ "
          rf"points from there to the planet. If the closest point lies <b>behind</b> the planet, the spacecraft is pulled along and gains energy. In front of it, it is held back. Here $\Delta E={number(dE, 1)}\ \mathrm{{km^2/s^2}}$, so it passes "
          f"{'behind' if dE > 0 else 'in front of'} {NAME[b['planet']]}. At this altitude the change of energy can be anything between")
    T.eq(rf"\Delta E_{{\min}}={number(b['dE_min'], 1)}\ \mathrm{{km^2/s^2}}\quad(\theta={number(np.degrees(b['theta_worst']), 0)}^\circ)\,,\qquad"
         rf"\Delta E_{{\max}}={number(b['dE_max'], 1)}\ \mathrm{{km^2/s^2}}\quad(\theta={number(np.degrees(b['theta_best']), 0)}^\circ)")


def _sun(T, b):
    p, o1, o2 = NAME[b["planet"]], b["before"], b["after"]
    T.par("Add the velocity of the planet again, and the spacecraft has its new velocity about the Sun:")
    T.eq(rf"{V_OUT}={V_P}+{VO}={numbers(b['V_out'], 3)}{KMS}")
    v1, v2 = np.linalg.norm(b["V_in"]), np.linalg.norm(b["V_out"])
    T.eq(rf"|{V_IN}|={number(v1, 3)}{KMS}\qquad\rightarrow\qquad|{V_OUT}|={number(v2, 3)}{KMS}")
    T.par(rf"Seen from the planet the speed did not change; seen from the Sun it changed by {number(v2 - v1, 3)} km/s. The place is the same, so the change of the energy is that of $v^2/2$. "
          rf"Insert ${V_IN}={V_P}+{VI}$ and ${V_OUT}={V_P}+{VO}$; the terms ${V_P}^2$ and ${VINF}^2$ cancel:")
    dv = b["dv"]
    T.lines([rf"\Delta E&=\frac{{|{V_OUT}|^2-|{V_IN}|^2}}{{2}}={V_P}\cdot\left({VO}-{VI}\right)", rf"&={dot(b['v_planet'], dv, 3, 3)}", rf"&={number(b['dE'], 2)}\ \mathrm{{km^2/s^2}}"])
    T.head(f"Where does the energy {'come from' if b['dE'] > 0 else 'go'}?")
    T.par(rf"{'From' if b['dE'] > 0 else 'To'} the motion of {p} about the Sun. The planet is so heavy that it does not notice: a "
          rf"spacecraft of 1,000 kg changes its speed by")
    MP = b["mu"] / 6.6743e-20
    T.eq(rf"\frac{{1000\ \mathrm{{kg}}}}{{{power(MP, 2)}\ \mathrm{{kg}}}}\cdot|\Delta\mathbf{{v}}|={power(1000.0 / MP * np.linalg.norm(dv) * 1e3, 1)}\ \mathrm{{m/s}}")
    T.head("The new orbit", False)
    T.par("The new orbit follows from the new velocity at the same place, with the usual formulas:")
    r = np.linalg.norm(b["r_planet"])
    T.eq(rf"E=\frac{{|{V_OUT}|^2}}{{2}}-\frac{{\mu_\odot}}{{r}}=\frac{{{number(v2, 3)}^2}}{{2}}-\frac{{{power(C.GM['SUN'], 5)}}}{{{power(r, 5)}}}={number(o2['E'], 2)}\ \mathrm{{km^2/s^2}}\,,"
         rf"\qquad a=-\frac{{\mu_\odot}}{{2E}}={_au(o2['a'])}\ \mathrm{{au}}")
    rows = [("Semi-major axis [au]", _au(o1["a"]), _au(o2["a"])), ("Eccentricity", number(o1["e"], 4), number(o2["e"], 4)),
            ("Closest to the Sun [au]", _au(o1["rp"]), _au(o2["rp"])),
            ("Farthest from the Sun [au]", *(_au(o["ra"]) if np.isfinite(o["ra"]) else "leaves the Solar System" for o in (o1, o2))),
            ("Inclination [°]", number(o1["i"], 2), number(o2["i"], 2)),
            ("Period [years]", *(number(o["period"] / C.JULIAN_YEAR, 3) if np.isfinite(o["period"]) else "–" for o in (o1, o2)))]
    real = b.get("real")
    head = "<th align='left'></th><th align='right'>Before</th><th align='right'>After</th>" + ("<th align='right'>Flown, after</th>" if real else "")
    flown = {"Semi-major axis [au]": lambda q: number(q["a_au"], 3 if abs(q["a_au"]) < 30 else 1), "Eccentricity": lambda q: number(q["e"], 4), "Inclination [°]": lambda q: number(q["i_deg"], 2)}
    body = "".join(f"<tr><td>{n}</td><td align='right'>{x}</td><td align='right'>{y}</td>" + (f"<td align='right'>{flown[n](real['after']) if n in flown else ''}</td>" if real else "") + "</tr>"
                   for n, x, y in rows)
    T.out.append(f"<table cellpadding='4' style='margin:6px 0 8px 0;'><tr>{head}</tr>{body}</table>")
    if real:
        q = real["after"]
        same = number(o2["a"] / C.AU, 3) == number(q["a_au"], 3) and number(o2["i"], 2) == number(q["i_deg"], 2)
        T.par(f"The last column is the orbit that the spacecraft really had {q['days']} days after the flyby. " +
              ("The simple calculation of this lesson gives the same numbers." if same else
               "It differs a little, because the planet still pulls outside the sphere of influence, and because of small burns."))


def _again(T, b):
    p = NAME[b["planet"]]
    P = b["own"]["period"]
    T.par(rf"If the new orbit is closed, the spacecraft always comes back to the point where it met {p}: this point is on the orbit. If the planet is there again at the same time, the two meet again, and "
          rf"another flyby is possible. This happens if $q$ revolutions of the spacecraft take as long as $p$ revolutions of the planet, a <b>resonance</b> $p:q$:")
    T.eq(rf"q\,T=p\,T_{{\mathrm{{P}}}}\,,\qquad T=2\pi\sqrt{{\frac{{a^3}}{{\mu_\odot}}}}\,,\qquad T_{{\mathrm{{P}}}}={number(P / C.DAY, 1)}\ \mathrm{{days}}")
    per = b["after"]["period"]
    T.par("Now the orbit has " + (f"a period of {per / C.DAY:,.1f} days, {per / P:.4f} times that of {p}." if np.isfinite(per) else "no period: the spacecraft leaves the Solar System.") +
          r" The plot shows the period for every direction $\theta$ of $\mathbf{B}$ at this altitude, and the resonances. <b>Click on one of them to aim at it.</b>")
    if b["resonances"]:
        seen = {}
        for m, n, th in b["resonances"]:
            seen.setdefault((m, n), []).append(rf"{number(np.degrees(th), 1)}^\circ")
        T.lines([rf"{m}:{n}\qquad&\theta=" + r"\ \ \mathrm{or}\ \ ".join(v) for (m, n), v in list(seen.items())[:5]])
    else:
        T.par("At this altitude no simple resonance can be reached.")
    hit = next((q for q in b["resonances"] if np.isfinite(per) and abs(per / P - q[0] / q[1]) < 0.002), None)
    if hit:
        T.par(f"<b>This flyby leads into the resonance {hit[0]}:{hit[1]}.</b> After {hit[1]} revolutions of the spacecraft and {hit[0]} of {p} the two meet again.")
    T.head("What stays the same")
    T.par(rf"At every flyby of the same planet ${VINF}$ has the same size. In terms of the orbit about the Sun this is a rule of the three-body problem. For a planet on "
          "a circle of radius $r$ it says that Tisserand's parameter does not change:")
    T.eq(r"\mathcal{T}=\frac{r}{a}+2\cos i\,\sqrt{\frac{a}{r}\left(1-e^2\right)}\,,\qquad" + rf"\left(\frac{{{VINF}}}{{V_{{\mathrm{{P}}}}}}\right)^2=3-\mathcal{{T}}")
    t1, t2 = b["tisserand"]
    T.eq(rf"\mathcal{{T}}_{{\mathrm{{before}}}}={number(t1, 4)}\,,\qquad\mathcal{{T}}_{{\mathrm{{after}}}}={number(t2, 4)}")
    T.par("The small difference comes from the orbit of the planet, which is not exactly a circle. Flybys of one planet can therefore only move the spacecraft along one curve in a graph of the closest "
          "against the farthest point from the Sun. To get off this curve one needs another planet, or a burn. The page Moon tours draws these curves for the "
          "moons of the giant planets.")


PARTS = (_velocity, _path, _turn, _bplane, _close, _way, _sun, _again)


def step_html(b, k, theme):
    T = Text(theme)
    T.title(STEPS[k])
    PARTS[k](T, b)
    if k == len(STEPS) - 1:
        T.par(f"<i>Sources: {SOURCES}</i>")
    return T.html()
