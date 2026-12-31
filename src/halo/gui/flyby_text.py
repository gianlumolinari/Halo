"""The text of the lesson on gravity assists: eight steps, in symbols and with the numbers of halo.flyby_steps.build."""
from __future__ import annotations

import numpy as np

from .. import constants as C
from .frames_text import Text, _paren, dot, number, numbers, power

STEPS = ("Hyperbolic excess velocity", "Planetocentric hyperbola", "Turn angle", "B-plane and aiming point", "Minimum altitude and impact radius",
         "Direction of the deflection", "Heliocentric velocity and orbit", "Resonant return")
SOURCES = ("Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), chapters 2 and 8, in particular section 8.9 for the flyby. "
           "Walter, Astronautics, 3rd ed. (2018), section 9.5, for the B-plane and the deflection. Kemble, Interplanetary Mission Analysis and Design (2006), section 1.3.2, for the aiming point. "
           "Strange and Longuski, Journal of Spacecraft and Rockets 39 (2002), pages 9 to 16, for the Tisserand parameter and its graph.")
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
    T.par(rf"Let ${V_P}$ be the heliocentric velocity of {p} and ${V_IN}$ the heliocentric velocity of the spacecraft on its incoming orbit, both at the epoch of the encounter and in the ecliptic J2000 frame:")
    T.eq(rf"{V_P}={numbers(b['v_planet'], 3)}{KMS}\,,\qquad{V_IN}={numbers(b['V_in'], 3)}{KMS}")
    T.par(rf"The flyby is determined by the velocity <b>relative to the planet</b>. The hyperbolic excess velocity ${VI}$ is the relative velocity at a large distance on the incoming branch, where the gravitational "
          "attraction of the planet is negligible (Curtis, eq. 8.72):")
    T.eq(rf"{VI}={V_IN}-{V_P}={numbers(b['vinf_in'], 3)}{KMS}")
    x, y, z = b["vinf_in"]
    T.eq(rf"{VINF}=|{VI}|=\sqrt{{{'+'.join(('(' + number(q, 3) + ')' if q < 0 else number(q, 3)) + '^2' for q in (x, y, z))}}}={number(b['vinf'], 3)}{KMS}")
    T.par("The plot displays the heliocentric orbits and the velocity triangle that is formed by the three vectors at the encounter.")
    T.head("Patched-conic approximation")
    T.par("In the patched-conic approximation the trajectory is a conic about the planet inside its sphere of influence and a conic about the Sun outside it (Curtis, section 8.5). The radius of the sphere of influence "
          "is a conventional estimate and not a sharp boundary (Curtis, eq. 8.34):")
    m = b["mu"] / C.GM["SUN"]
    r = np.linalg.norm(b["r_planet"])
    T.eq(rf"r_{{\mathrm{{SOI}}}}=r\left(\frac{{\mu_{{\mathrm{{P}}}}}}{{\mu_{{\odot}}}}\right)^{{2/5}}={power(r, 3)}\cdot({power(m, 3)})^{{2/5}}={power(r * m**0.4, 2)}\ \mathrm{{km}}")
    T.par(f"This radius is {100 * m**0.4:.2g} % of the distance to the Sun. On the scale of the heliocentric orbit the flyby is therefore approximated by an instantaneous change of the velocity at a fixed position.")


def _path(T, b):
    p = NAME[b["planet"]]
    T.par(rf"Relative to the planet, with the gravitational parameter $\mu={_km(b['mu'], 1)}\ \mathrm{{km^3/s^2}}$, the trajectory is a conic. Since the potential energy vanishes at infinity, the specific energy is "
          rf"determined by ${VINF}$ (Curtis, eqs. 2.57 and 2.113):")
    T.eq(rf"\varepsilon=\frac{{v^2}}{{2}}-\frac{{\mu}}{{r}}=\frac{{{VINF}^2}}{{2}}={number(b['vinf']**2 / 2, 3)}\ \mathrm{{km^2/s^2}}>0")
    T.par("The energy is positive, and the trajectory is therefore a hyperbola. The energy determines the semi-major axis, which is negative for a hyperbola in the convention used here, and the speed at the distance $r$ "
          "(Curtis, eqs. 2.112 and 2.113, with a positive semi-major axis):")
    T.eq(rf"a=-\frac{{\mu}}{{{VINF}^2}}=-\frac{{{_km(b['mu'], 1)}}}{{{number(b['vinf'], 3)}^2}}={_km(b['a'], 1)}\ \mathrm{{km}}\,,\qquad v=\sqrt{{{VINF}^2+\frac{{2\mu}}{{r}}}}")
    T.par(rf"The periapsis radius is a design parameter. Here the periapsis altitude is {b['altitude']:,.0f} km, and the radius of {p} is {b['R']:,.1f} km:")
    T.eq(rf"r_p=R+h={_km(b['R'], 1)}+{_km(b['altitude'], 1)}={_km(b['rp'], 1)}\ \mathrm{{km}}")
    T.head("Eccentricity and periapsis speed", False)
    T.par("The periapsis radius is $r_p=a(1-e)$ (Curtis, eq. 2.73). The eccentricity is therefore (Curtis, eq. 8.38)")
    T.eq(rf"e=1-\frac{{r_p}}{{a}}=1+\frac{{r_p\,{VINF}^2}}{{\mu}}=1+\frac{{{_km(b['rp'], 1)}\cdot{number(b['vinf'], 3)}^2}}{{{_km(b['mu'], 1)}}}={number(b['e'], 5)}")
    T.par("The speed has its maximum at the periapsis (Curtis, eq. 8.40):")
    T.eq(rf"v_p=\sqrt{{{number(b['vinf'], 3)}^2+\frac{{2\cdot{_km(b['mu'], 1)}}}{{{_km(b['rp'], 1)}}}}}={number(b['vp'], 3)}{KMS}")
    T.par(rf"The speed depends only on the distance. It increases up to the periapsis, decreases symmetrically on the outgoing branch, as displayed in the plot, and approaches ${VINF}$ again. <b>Relative to the planet, an "
          "unpowered flyby changes the direction of the excess velocity and conserves its magnitude</b> (Curtis, section 8.9).")


def _turn(T, b):
    d = np.degrees(b["turn"])
    T.head("Turn angle of the excess velocity", False)
    T.par(r"The angle $\delta$ between the incoming and the outgoing excess velocity depends on the eccentricity only (Curtis, eqs. 2.100 and 8.38):")
    T.eq(rf"\sin\frac{{\delta}}{{2}}=\frac{{1}}{{e}}=\frac{{1}}{{1+r_p\,{VINF}^2/\mu}}\qquad\Rightarrow\qquad\delta=2\arcsin\frac{{1}}{{{number(b['e'], 5)}}}={number(d, 2)}^\circ")
    T.par(rf"The turn angle therefore increases<ul style='margin:0;'><li>with decreasing periapsis radius $r_p$,</li><li>with decreasing excess speed ${VINF}$,</li>"
          r"<li>with increasing gravitational parameter $\mu$ of the planet.</li></ul>")
    T.par("The plot displays the turn angle as a function of the periapsis altitude for the same excess speed. The marker denotes the present flyby.")
    T.head("Derivation")
    T.par(r"Both branches of a hyperbola approach straight lines, the asymptotes. On the conic $r=p/(1+e\cos\nu)$ (Curtis, eq. 2.45), with the semi-latus rectum $p$ and the true anomaly $\nu$, the distance tends to infinity for "
          r"$1+e\cos\nu\rightarrow 0$. The true anomaly of the asymptote is therefore (Curtis, eq. 2.97)")
    nu = np.degrees(np.arccos(-1 / b["e"]))
    T.eq(rf"\cos\nu_\infty=-\frac{{1}}{{e}}\qquad\Rightarrow\qquad\nu_\infty={number(nu, 2)}^\circ")
    T.par(r"The true anomaly is measured from the periapsis, so that the position vector rotates by $2\nu_\infty$ from one asymptote to the other. For rectilinear motion without gravitational attraction this angle would be "
          r"$180^\circ$. The difference is the rotation of the velocity:")
    T.eq(rf"\delta=2\nu_\infty-180^\circ\qquad\Rightarrow\qquad\sin\frac{{\delta}}{{2}}=-\cos\nu_\infty=\frac{{1}}{{e}}")
    T.eq(rf"\delta=2\arcsin\frac{{1}}{{e}}=2\arcsin\frac{{1}}{{{number(b['e'], 5)}}}={number(d, 2)}^\circ")
    T.head("Equivalent impulsive manoeuvre", False)
    T.par(rf"The deflection requires no propellant. An impulsive manoeuvre that rotates the velocity ${VINF}$ by the same angle at a large distance from the planet has the magnitude (Walter, fig. 9.16)")
    dv = 2 * b["vinf"] / b["e"]
    T.eq(rf"|\Delta\mathbf{{v}}|=2\,{VINF}\sin\frac{{\delta}}{{2}}=\frac{{2\,{VINF}}}{{e}}=\frac{{2\cdot{number(b['vinf'], 3)}}}{{{number(b['e'], 5)}}}={number(dv, 3)}{KMS}")


def _bplane(T, b):
    T.par(rf"At a large distance before the flyby the relative trajectory practically coincides with the incoming asymptote, and a small transverse manoeuvre displaces this line parallel to itself (Kemble, section 1.3.2). The "
          "flyby is therefore specified by the point at which the asymptote intersects a reference plane. The <b>B-plane</b> is the plane through the centre of the planet that is perpendicular to the incoming "
          "asymptote (Walter, section 9.5.3).")
    T.head("Axes of the B-plane")
    T.par("An orthonormal frame is defined. Its first axis is the direction of the incoming asymptote:")
    T.eq(rf"\hat{{\mathbf{{S}}}}=\frac{{{VI}}}{{{VINF}}}={numbers(b['S'], 5)}")
    T.par(r"The other two axes lie in the B-plane and depend on a reference direction, which has to be stated together with the components. Here the reference direction is the pole of the ecliptic, "
          r"$\hat{\mathbf{k}}=(0,0,1)$; the equator of the planet is also in use (Kemble, section 1.3.2; Walter, fig. 9.17). The axis $\hat{\mathbf{T}}$ is perpendicular to $\hat{\mathbf{k}}$ and therefore parallel to the "
          r"ecliptic. The axis $\hat{\mathbf{R}}$ completes the right-handed frame and has a negative component along $\hat{\mathbf{k}}$:")
    T.eq(rf"\hat{{\mathbf{{T}}}}=\frac{{\hat{{\mathbf{{S}}}}\times\hat{{\mathbf{{k}}}}}}{{|\hat{{\mathbf{{S}}}}\times\hat{{\mathbf{{k}}}}|}}={numbers(b['T'], 5)}\,,\qquad"
         rf"\hat{{\mathbf{{R}}}}=\hat{{\mathbf{{S}}}}\times\hat{{\mathbf{{T}}}}={numbers(b['Rh'], 5)}")
    T.head("Magnitude and components of the vector B", False)
    T.par(r"The vector $\mathbf{B}$ is directed from the centre of the planet to the intersection of the asymptote with the B-plane. Its magnitude, the aiming radius, is the distance of closest approach in the absence of "
          r"gravitational attraction. It follows from the conservation of the angular momentum between infinity and the periapsis and is equivalent to Curtis, eq. 8.57:")
    T.eq(rf"|\mathbf{{B}}|\,{VINF}=r_p\,v_p\qquad\Rightarrow\qquad|\mathbf{{B}}|=\frac{{r_p\,v_p}}{{{VINF}}}=\frac{{{_km(b['rp'], 1)}\cdot{number(b['vp'], 3)}}}{{{number(b['vinf'], 3)}}}"
         rf"={_km(b['b'], 0)}\ \mathrm{{km}}")
    th = np.degrees(b["theta"]) % 360
    T.par(rf"The direction of $\mathbf{{B}}$ is given by the angle $\theta$ from $\hat{{\mathbf{{T}}}}$ towards $\hat{{\mathbf{{R}}}}$, here ${number(th, 1)}^\circ$. The aiming point is specified by the two components")
    T.lines([rf"\mathbf{{B}}\cdot\hat{{\mathbf{{T}}}}&=|\mathbf{{B}}|\cos\theta={_km(b['b'], 0)}\cdot{_paren(number(np.cos(b['theta']), 5))}={_km(b['b'] * np.cos(b['theta']), 0)}\ \mathrm{{km}}",
             rf"\mathbf{{B}}\cdot\hat{{\mathbf{{R}}}}&=|\mathbf{{B}}|\sin\theta={_km(b['b'], 0)}\cdot{_paren(number(np.sin(b['theta']), 5))}={_km(b['b'] * np.sin(b['theta']), 0)}\ \mathrm{{km}}"])
    T.par("The plot displays the B-plane in the direction of the incoming asymptote. <b>Click a point of the plane to select another aiming point</b>; all numerical values are recomputed for it.")


def _close(T, b):
    p = NAME[b["planet"]]
    T.par(rf"The gravitational attraction reduces the periapsis radius to a value smaller than $|\mathbf{{B}}|$. Substitution of $v_p^2={VINF}^2+2\mu/r_p$ into the relation of the preceding step yields")
    T.eq(rf"|\mathbf{{B}}|^2=r_p^2+\frac{{2\mu\,r_p}}{{{VINF}^2}}\qquad\Rightarrow\qquad r_p=\sqrt{{\frac{{\mu^2}}{{{VINF}^4}}+|\mathbf{{B}}|^2}}-\frac{{\mu}}{{{VINF}^2}}")
    T.par(rf"For $r_p=R$ the trajectory is tangent to the surface. The corresponding aiming radius is the <b>impact radius</b>:")
    T.eq(rf"B_{{\mathrm{{impact}}}}=R\sqrt{{1+\frac{{2\mu}}{{R\,{VINF}^2}}}}={_km(b['R'], 1)}\cdot{number(b['b_impact'] / b['R'], 4)}={_km(b['b_impact'], 0)}\ \mathrm{{km}}")
    T.par(f"Every asymptote that intersects the B-plane inside this circle corresponds to an impact on {p}. The impact radius is {b['b_impact'] / b['R']:.2f} times the radius of the planet. In addition, a "
          f"margin for the atmosphere and for navigation errors is required (Walter, section 9.5.3). For a minimum altitude of {b['r_min'] - b['R']:,.0f} km the limits are")
    T.eq(rf"r_{{\min}}={_km(b['r_min'], 0)}\ \mathrm{{km}}\qquad\Rightarrow\qquad B_{{\min}}={_km(b['b_min'], 0)}\ \mathrm{{km}}\,,\qquad\delta_{{\max}}={number(np.degrees(b['turn_max']), 1)}^\circ")
    if b["rp"] < b["r_min"]:
        T.par("<b>The present flyby violates this limit.</b>")
    T.head("Sensitivity to an error of the aiming point")
    T.par(rf"Consider a small error of $|\mathbf{{B}}|$. The differentiation of the preceding relation yields the corresponding error of the periapsis radius:")
    T.eq(rf"\frac{{dr_p}}{{d|\mathbf{{B}}|}}=\frac{{|\mathbf{{B}}|}}{{r_p+\mu/{VINF}^2}}=\frac{{{_km(b['b'], 0)}}}{{{_km(b['rp'], 0)}+{_km(-b['a'], 0)}}}={number(b['drp_db'], 3)}\ \mathrm{{km\ per\ km}}")
    T.par(rf"With $\sin(\delta/2)=1/e$ and $e=1+r_p{VINF}^2/\mu$, the change of the turn angle and of the outgoing velocity is")
    T.eq(rf"\frac{{d\delta}}{{d|\mathbf{{B}}|}}=-\frac{{2}}{{e\sqrt{{e^2-1}}}}\,\frac{{{VINF}^2}}{{\mu}}\,\frac{{dr_p}}{{d|\mathbf{{B}}|}}\,,\qquad"
         rf"{VINF}\left|\frac{{d\delta}}{{d|\mathbf{{B}}|}}\right|={number(1e3 * b['dv_db'], 3)}\ \mathrm{{m/s\ per\ km}}")
    T.par("The last value is the magnitude of the manoeuvre after the flyby that compensates this change of the direction, for each kilometre of error of the aiming radius. The aiming point can be changed by a small "
          "transverse manoeuvre at a large distance before the encounter (Kemble, section 1.3.2).")


def _way(T, b):
    d = b["turn"]
    T.par(r"The magnitude $|\mathbf{B}|$ determines the turn angle, and the direction of $\mathbf{B}$ determines the <b>direction of the deflection</b>. The gravitational acceleration is directed towards the planet, so "
          r"that the velocity is rotated by $\delta$ in the plane of $\hat{\mathbf{S}}$ and $\hat{\mathbf{B}}$ towards $-\hat{\mathbf{B}}$ (rotation of the excess velocity by the turn angle: Walter, section 9.5.4):")
    T.eq(rf"{VO}={VINF}\,(\cos\delta\ \hat{{\mathbf{{S}}}}-\sin\delta\ \hat{{\mathbf{{B}}}})\,,\qquad\hat{{\mathbf{{B}}}}=\cos\theta\ \hat{{\mathbf{{T}}}}+\sin\theta\ \hat{{\mathbf{{R}}}}={numbers(b['Bh'], 5)}")
    T.eq(rf"{VO}={number(b['vinf'], 3)}\cdot\cos{number(np.degrees(d), 2)}^\circ\,{numbers(b['S'], 5)}-{number(b['vinf'], 3)}\cdot\sin{number(np.degrees(d), 2)}^\circ\,"
         rf"{numbers(b['Bh'], 5)}={numbers(b['vinf_out'], 3)}{KMS}")
    T.par(rf"The magnitude {number(np.linalg.norm(b['vinf_out']), 3)} km/s is unchanged. For a fixed $|\mathbf{{B}}|$ and $\theta$ between $0^\circ$ and $360^\circ$, the attainable vectors ${VO}$ form a circular cone with the "
          r"half-angle $\delta$ about the direction of arrival. The plot displays the corresponding trajectories.")
    T.head("Leading-side and trailing-side flybys", False)
    T.par("The change of the specific heliocentric energy, which is derived in the next step, is")
    T.eq(rf"\Delta E={V_P}\cdot\left({VO}-{VI}\right)={VINF}\left[(\cos\delta-1)\ {V_P}\cdot\hat{{\mathbf{{S}}}}-\sin\delta\ {V_P}\cdot\hat{{\mathbf{{B}}}}\right]")
    dE = float(b["v_planet"] @ (b["vinf_out"] - b["vinf_in"]))
    T.par(rf"Only the last term depends on $\theta$. It is positive if $\mathbf{{B}}$ has a negative component along the velocity of the planet. The sign of the total change is determined by the position of the periapsis, because "
          rf"${VO}-{VI}$ is directed from the periapsis to the centre of the planet (Curtis, section 8.9). The energy increases for a periapsis on the <b>trailing side</b> of the planet and decreases for a periapsis on the "
          rf"<b>leading side</b>. Here $\Delta E={number(dE, 1)}\ \mathrm{{km^2/s^2}}$, and the periapsis is on the {'trailing' if dE > 0 else 'leading'} side of {NAME[b['planet']]}. For this altitude the change of the "
          "energy is bounded by")
    T.eq(rf"\Delta E_{{\min}}={number(b['dE_min'], 1)}\ \mathrm{{km^2/s^2}}\quad(\theta={number(np.degrees(b['theta_worst']), 0)}^\circ)\,,\qquad"
         rf"\Delta E_{{\max}}={number(b['dE_max'], 1)}\ \mathrm{{km^2/s^2}}\quad(\theta={number(np.degrees(b['theta_best']), 0)}^\circ)")


def _sun(T, b):
    p, o1, o2 = NAME[b["planet"]], b["before"], b["after"]
    T.par("The heliocentric velocity after the flyby is the sum of the velocity of the planet and the outgoing excess velocity (Curtis, eq. 8.73):")
    T.eq(rf"{V_OUT}={V_P}+{VO}={numbers(b['V_out'], 3)}{KMS}")
    v1, v2 = np.linalg.norm(b["V_in"]), np.linalg.norm(b["V_out"])
    T.eq(rf"|{V_IN}|={number(v1, 3)}{KMS}\qquad\rightarrow\qquad|{V_OUT}|={number(v2, 3)}{KMS}")
    T.par(rf"The planetocentric speed at infinity is conserved, whereas the heliocentric speed changes by {number(v2 - v1, 3)} km/s. In the patched-conic approximation the heliocentric position is unchanged, so that the change of "
          rf"the energy equals the change of $v^2/2$. Substitution of ${V_IN}={V_P}+{VI}$ and ${V_OUT}={V_P}+{VO}$ yields, since the terms ${V_P}^2$ and ${VINF}^2$ cancel,")
    dv = b["dv"]
    T.lines([rf"\Delta E&=\frac{{|{V_OUT}|^2-|{V_IN}|^2}}{{2}}={V_P}\cdot\left({VO}-{VI}\right)", rf"&={dot(b['v_planet'], dv, 3, 3)}", rf"&={number(b['dE'], 2)}\ \mathrm{{km^2/s^2}}"])
    T.head("Energy exchange with the planet")
    T.par(rf"The energy is transferred {'from' if b['dE'] > 0 else 'to'} the heliocentric motion of {p}. By the conservation of momentum, a flyby of a spacecraft with a mass of 1,000 kg changes the velocity of the planet by the "
          rf"negligible amount")
    MP = b["mu"] / 6.6743e-20
    T.eq(rf"\frac{{1000\ \mathrm{{kg}}}}{{{power(MP, 2)}\ \mathrm{{kg}}}}\cdot|\Delta\mathbf{{v}}|={power(1000.0 / MP * np.linalg.norm(dv) * 1e3, 1)}\ \mathrm{{m/s}}")
    T.head("Heliocentric orbit after the flyby", False)
    T.par("The orbital elements after the flyby follow from the heliocentric position and the new velocity (Curtis, eqs. 2.57 and 2.80 for the energy and the semi-major axis):")
    r = np.linalg.norm(b["r_planet"])
    T.eq(rf"E=\frac{{|{V_OUT}|^2}}{{2}}-\frac{{\mu_\odot}}{{r}}=\frac{{{number(v2, 3)}^2}}{{2}}-\frac{{{power(C.GM['SUN'], 5)}}}{{{power(r, 5)}}}={number(o2['E'], 2)}\ \mathrm{{km^2/s^2}}\,,"
         rf"\qquad a=-\frac{{\mu_\odot}}{{2E}}={_au(o2['a'])}\ \mathrm{{au}}")
    rows = [("Semi-major axis [au]", _au(o1["a"]), _au(o2["a"])), ("Eccentricity", number(o1["e"], 4), number(o2["e"], 4)),
            ("Perihelion distance [au]", _au(o1["rp"]), _au(o2["rp"])),
            ("Aphelion distance [au]", *(_au(o["ra"]) if np.isfinite(o["ra"]) else "unbounded" for o in (o1, o2))),
            ("Inclination [°]", number(o1["i"], 2), number(o2["i"], 2)),
            ("Period [years]", *(number(o["period"] / C.JULIAN_YEAR, 3) if np.isfinite(o["period"]) else "–" for o in (o1, o2)))]
    real = b.get("real")
    head = "<th align='left'></th><th align='right'>Before</th><th align='right'>After</th>" + ("<th align='right'>Published trajectory, after</th>" if real else "")
    flown = {"Semi-major axis [au]": lambda q: number(q["a_au"], 3 if abs(q["a_au"]) < 30 else 1), "Eccentricity": lambda q: number(q["e"], 4), "Inclination [°]": lambda q: number(q["i_deg"], 2)}
    body = "".join(f"<tr><td>{n}</td><td align='right'>{x}</td><td align='right'>{y}</td>" + (f"<td align='right'>{flown[n](real['after']) if n in flown else ''}</td>" if real else "") + "</tr>"
                   for n, x, y in rows)
    T.out.append(f"<table cellpadding='4' style='margin:6px 0 8px 0;'><tr>{head}</tr>{body}</table>")
    if real:
        q = real["after"]
        same = number(o2["a"] / C.AU, 3) == number(q["a_au"], 3) and number(o2["i"], 2) == number(q["i_deg"], 2)
        T.par(f"The last column contains the osculating elements of the spacecraft trajectory published by JPL, {q['days']} days after the flyby. " +
              ("The patched-conic approximation reproduces them to the number of digits displayed." if same else
               "The patched-conic approximation neglects the attraction of the planet outside its sphere of influence and all manoeuvres of the spacecraft, and differs from these values accordingly."))


def _again(T, b):
    p = NAME[b["planet"]]
    P = b["own"]["period"]
    T.par(rf"If the heliocentric orbit after the flyby is elliptic, the spacecraft returns to the position of the encounter after every revolution. A further encounter with {p} occurs at this position if $q$ revolutions of the "
          rf"spacecraft and $p$ revolutions of the planet have the same duration, which defines the <b>resonance</b> $p:q$ (period of an orbit: Curtis, eq. 2.83):")
    T.eq(rf"q\,T=p\,T_{{\mathrm{{P}}}}\,,\qquad T=2\pi\sqrt{{\frac{{a^3}}{{\mu_\odot}}}}\,,\qquad T_{{\mathrm{{P}}}}={number(P / C.DAY, 1)}\ \mathrm{{days}}")
    per = b["after"]["period"]
    T.par("The present orbit " + (f"has a period of {per / C.DAY:,.1f} days, which is {per / P:.4f} times the period of {p}." if np.isfinite(per) else "is unbounded and has no period.") +
          r" The plot displays the period as a function of the direction $\theta$ of $\mathbf{B}$ at this altitude, together with the resonances. <b>Click a resonance to select the corresponding aiming point.</b>")
    if b["resonances"]:
        seen = {}
        for m, n, th in b["resonances"]:
            seen.setdefault((m, n), []).append(rf"{number(np.degrees(th), 1)}^\circ")
        T.lines([rf"{m}:{n}\qquad&\theta=" + r"\ \ \mathrm{or}\ \ ".join(v) for (m, n), v in list(seen.items())[:5]])
    else:
        T.par(r"No resonance with $p+q\leq 9$ can be reached at this altitude.")
    hit = next((q for q in b["resonances"] if np.isfinite(per) and abs(per / P - q[0] / q[1]) < 0.002), None)
    if hit:
        T.par(f"<b>The present flyby leads to the resonance {hit[0]}:{hit[1]}.</b> The next encounter occurs after {hit[1]} revolutions of the spacecraft and {hit[0]} revolutions of {p}.")
    T.head("Conservation of the Tisserand parameter")
    T.par(rf"In the patched-conic approximation the excess speed ${VINF}$ is unchanged when the spacecraft returns to the same position without a manoeuvre. For a planet on a circular orbit of radius $r$ it is the same at every encounter, "
          rf"which is equivalent to the conservation of the Tisserand parameter (Strange and Longuski, eq. 1). Its relation to ${VINF}$ follows from the law of cosines for the velocity relative to the planet:")
    T.eq(r"\mathcal{T}=\frac{r}{a}+2\cos i\,\sqrt{\frac{a}{r}\left(1-e^2\right)}\,,\qquad" + rf"\left(\frac{{{VINF}}}{{V_{{\mathrm{{P}}}}}}\right)^2=3-\mathcal{{T}}")
    t1, t2 = b["tisserand"]
    T.eq(rf"\mathcal{{T}}_{{\mathrm{{before}}}}={number(t1, 4)}\,,\qquad\mathcal{{T}}_{{\mathrm{{after}}}}={number(t2, 4)}")
    T.par("The difference between the two values is due to the eccentricity of the orbit of the planet and to its inclination to the ecliptic, to which $i$ refers here. In the approximation of a circular orbit, successive flybys of one planet change the heliocentric orbit only along one contour of constant "
          "excess speed in the Tisserand graph (Strange and Longuski, pages 10 and 11). A flyby of another planet or a manoeuvre is required to leave this contour. The page Moon tours displays these contours for the "
          "moons of the giant planets.")


PARTS = (_velocity, _path, _turn, _bplane, _close, _way, _sun, _again)


def step_html(b, k, theme):
    T = Text(theme)
    T.title(STEPS[k])
    PARTS[k](T, b)
    if k == len(STEPS) - 1:
        T.par(f"<i>Sources: {SOURCES}</i>")
    return T.html()
