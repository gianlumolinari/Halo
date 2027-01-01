"""The theory of one family of periodic orbits: where it comes from, the linear motion or the bifurcation it starts from, with
the numbers of the system, and the sources. Shown by the Theory panel of the page Periodic orbits above the general equations."""
from __future__ import annotations

import numpy as np

from .. import constants as K
from .. import workflows as S

DOEDEL = "Doedel et al., Elemental periodic orbits associated with the libration points in the circular restricted 3-body problem, Int. J. Bifurc. Chaos 17 (2007) 2625"
KOON = "Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design"
SZEBEHELY = "Szebehely, Theory of Orbits (1967)"
ZIMOVAN = ("Zimovan-Spreen, Howell and Davis, Near rectilinear halo orbits and nearby higher-period dynamical structures, Celest. Mech. Dyn. Astron. 132 (2020) 28")
ZIMOVAN_22 = "Zimovan-Spreen, Howell and Davis, Dynamical structures nearby NRHOs with applications to transfer design in cislunar space, J. Astronaut. Sci. 69 (2022) 718"
FOLTA = "Folta, Bosanac, Guzzetti and Howell, An Earth–Moon system trajectory design reference catalog, Acta Astronautica 110 (2015) 341"
BOSANAC = "Bosanac, Leveraging natural dynamical structures to explore multi-body systems, PhD thesis, Purdue University (2016)"
GREBOW = "Grebow, Generating periodic orbits in the circular restricted three-body problem, MS thesis, Purdue University (2006)"
HOWELL = "Howell, Three-dimensional, periodic, ‘halo’ orbits, Celest. Mech. 32 (1984) 53–71"
GOMEZ = "Gómez, Masdemont and Simó, Quasihalo orbits associated with libration points, J. Astronaut. Sci. 46 (1998) 135"
CURTIS = "Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014)"
JPL = "JPL Three-Body Periodic Orbit Catalog, ssd.jpl.nasa.gov/tools/periodic_orbits.html"


def _p(text):
    return f"<p style='margin:5px 0 0 0;'>{text}</p>"


def _eq(text, tex):
    return _p(text) + f"$${tex}$$"


def _c(m, point):
    x = float(np.atleast_1d(m.lagrange_points()[point])[0])
    return (1 - m.mu) / abs(x + m.mu)**3 + m.mu / abs(x - 1 + m.mu)**3


def _days(m, T):
    return f"{T * m.tstar / K.DAY:.3f}"


def _planar_linear(m, point):
    c = _c(m, point)
    w = np.sqrt((2 - c + np.sqrt(9 * c * c - 8 * c)) / 2)
    return (_eq(rf"Linearised motion in the plane about the point $x_L$, with the amplitude $A_x$ (Koon et al., eqs. 6.4.2 and 6.4.3). At {point}, $c={c:.5f}$",
                r"\begin{aligned}x-x_L&=-A_x\cos\omega t\,,\qquad y=\kappa A_x\sin\omega t\\\kappa&=\frac{\omega^2+1+2c}{2\omega}\,,\qquad c=\frac{1-\mu}{r_1^3}+\frac{\mu}{r_2^3}\end{aligned}")
            + _eq(r"Frequency, from the characteristic equation of the planar motion (Koon et al., Section 2.7). The period of the family tends to $2\pi/\omega$ as the amplitude tends to zero",
                  rf"\begin{{aligned}}\omega^2&=\frac{{2-c+\sqrt{{9c^2-8c}}}}{{2}}\\\frac{{2\pi}}{{\omega}}&={2 * np.pi / w:.5f}\ \mathrm{{TU}}={_days(m, 2 * np.pi / w)}\ \mathrm{{d}}\end{{aligned}}"))


def _lyapunov(m, point, e):
    return (_p(f"The planar Lyapunov orbits emanate from {point} in the plane of the primaries. At the collinear libration points the linearised equations of motion have two pairs of purely imaginary eigenvalues, and "
               "the pair of the motion in the plane gives rise to this family (Doedel et al., Section 2.2).")
            + _planar_linear(m, point)
            + _p(f"The halo orbits bifurcate from this family at the first branch point, and the axial orbits at the second (Doedel et al., Sections 3.4 and 3.5). In the Earth–Moon system the families of L1, L2 and L3 "
                 "terminate in orbits that collide with a primary (Section 3.1)."),
            (DOEDEL, KOON))


def _vertical(m, point, e):
    if point in ("L4", "L5"):
        return (_p(f"The vertical orbits emanate from {point}. The pair of imaginary eigenvalues of the motion perpendicular to the plane of the primaries exists for all mass ratios (Doedel et al., Section 2.2).")
                + _eq(r"Linearised motion perpendicular to the plane, from the equation of motion for $z$ with $r_1=r_2=1$ at the libration point. The period of the family tends to one revolution of the primaries",
                      rf"\ddot{{z}}=-z\,,\qquad T\rightarrow 2\pi\ \mathrm{{TU}}={_days(m, 2 * np.pi)}\ \mathrm{{d}}")
                + _p("The families of L4 and L5 are connected to each other and form a single family. At the midpoint it also meets the vertical family of L3. The family W4 (axial in the JPL catalogue) bifurcates from it "
                     "(Doedel et al., Sections 3.3 and 3.7)."),
                (DOEDEL, JPL))
    c = _c(m, point)
    end = {"L1": "a planar family of orbits about the larger primary", "L2": "a planar family of orbits about both primaries",
           "L3": "a planar family of orbits about both primaries; on the way it also meets the vertical family of L4 and L5"}[point]
    return (_p(f"The vertical orbits emanate from {point} perpendicular to the plane of the primaries. They originate from the second pair of purely imaginary eigenvalues of the linearised equations of motion "
               "(Doedel et al., Section 2.2).")
            + _eq(rf"Linearised motion perpendicular to the plane (Koon et al., eqs. 6.4.1 to 6.4.3), with $c={c:.5f}$ at {point}. The period tends to $2\pi/\sqrt{{c}}$ as the amplitude tends to zero",
                  rf"\begin{{aligned}}\ddot{{z}}&=-c\,z\,,\qquad c=\frac{{1-\mu}}{{r_1^3}}+\frac{{\mu}}{{r_2^3}}\\\frac{{2\pi}}{{\sqrt{{c}}}}&={2 * np.pi / np.sqrt(c):.5f}\ \mathrm{{TU}}={_days(m, 2 * np.pi / np.sqrt(c))}\ \mathrm{{d}}\end{{aligned}}")
            + _p(f"In the Earth–Moon system the axial orbits bifurcate at the first branch point of this family. Through a reverse period doubling the family connects to {end} (Doedel et al., Sections 3.3 and 3.5)."),
            (DOEDEL, KOON))


def _halo(north):
    def f(m, point, e):
        end = {"L1": "connects to a planar family of orbits about both primaries", "L2": "terminates in a collision orbit", "L3": "terminates in a collision orbit"}[point]
        near = (" The near-rectilinear halo orbits are the members with a close approach to the smaller primary; they are stable or nearly stable (Zimovan-Spreen et al. 2020, Section 3)." if point != "L3" else "")
        return (_p(f"The halo orbits of {point} bifurcate from the planar Lyapunov orbits at the first branch point of that family. The symmetry with respect to the plane $z=0$ is broken there, and two families arise, the northern "
                   f"and the southern one (Doedel et al., Section 3.4). The {'northern' if north else 'southern'} family is selected: its largest distance from the plane is {'north' if north else 'south'} of it.")
                + _eq(r"Condition for the bifurcation: the stability index $\nu_z$ of the planar orbit for displacements perpendicular to the plane is equal to 1, and the halo orbits begin with the same period "
                      "(Bosanac, eqs. 3.12 to 3.14; tangent bifurcation in Zimovan-Spreen et al. 2020, Section 3)",
                      r"\nu_z=\frac{1}{2}\left(\lambda_z+\frac{1}{\lambda_z}\right)=1")
                + _eq("Reflection that maps one family to the other (Doedel et al., eq. 5)", r"(x,\ y,\ z)\ \rightarrow\ (x,\ y,\ -z)")
                + _p(f"In the Earth–Moon system the family of {point} {end} (Doedel et al., Section 3.4).{near}"),
                (DOEDEL, HOWELL, BOSANAC, ZIMOVAN))
    return f


def _axial(m, point, e):
    return (_p(f"The axial orbits of {point} bifurcate from the planar Lyapunov orbits at the second branch point of that family and connect, at the other end, to the vertical orbits at their first branch point. They intersect the "
               "$x$ axis at two points, which explains the name (Doedel et al., Section 3.5).")
            + _eq("Periodicity condition: an orbit that intersects the $x$ axis perpendicularly at two different times is periodic. Axial orbits have this symmetry (Grebow, Section 3.3)",
                  r"y=z=\dot{x}=0\ \mathrm{at}\ t=0\ \mathrm{and}\ t=T/2")
            + _p("The family consists of two parts, which are related by the reflection in the plane $y=0$ (Doedel et al., Section 3.5)."),
            (DOEDEL, GREBOW, JPL))


def _w4(m, point, e):
    k = point[1]
    return (_p(f"This family is called axial in the JPL catalogue and W{k} in Doedel et al. It originates at a pitchfork bifurcation of the vertical family of {point} and connects to the halo family of L1. The northern part joins the "
               f"northern halo orbits and the southern part the southern ones (Doedel et al., Section 3.7)."),
            (DOEDEL, JPL))


def _triangular(m, point, e):
    b = 27 / 4 * m.mu * (1 - m.mu)
    s, l = (np.sqrt((1 + k * np.sqrt(1 - 4 * b)) / 2) for k in (1, -1))
    long = e["key"].startswith("long")
    w = l if long else s
    tail = (f"In the Earth–Moon system the long-period family of {point} ends on the short-period family, at a reverse period quadrupling (Doedel et al., Section 3.2)." if long else
            "The short-period family connects L4 to L5. Half-way it meets the planar Lyapunov family of L3 (Doedel et al., Section 3.2).")
    return (_p(rf"For a mass ratio below $\mu_2\approx0.0385$ the linearised equations of motion at {point} have two pairs of purely imaginary eigenvalues for the motion in the plane. They generally give rise to two families of planar "
               "periodic orbits, the short-period and the long-period family (Doedel et al., Section 2.2).")
            + _eq("Characteristic equation of the planar motion (Szebehely, Section 5.4)", r"\lambda^4+\lambda^2+\frac{27}{4}\,\mu(1-\mu)=0\,,\qquad\lambda=\pm i\omega")
            + _eq(f"Limit of the period for small amplitudes, {'long' if long else 'short'}-period family",
                  rf"\begin{{aligned}}\omega&={w:.6f}\\\frac{{2\pi}}{{\omega}}&={2 * np.pi / w:.5f}\ \mathrm{{TU}}={_days(m, 2 * np.pi / w)}\ \mathrm{{d}}\end{{aligned}}")
            + _p(tail),
            (DOEDEL, SZEBEHELY, JPL))


def _dro(m, point, e):
    return (_p(f"Distant retrograde orbits are planar orbits about the smaller primary. In the rotating frame they are traversed clockwise, and in the Earth–Moon system most members are stable (Folta et al., Section 4).")
            + _eq(r"Initial approximation of the first member: a circular two-body orbit of the radius $d$ about the smaller primary (speed from Curtis, eq. 2.63), with the rotation of the frame added. The correction and the "
                  "continuation then follow the general equations below",
                  r"\dot{y}_0=\sqrt{\frac{\mu}{d}}+d\,,\qquad T=\frac{2\pi}{1+\sqrt{\mu/d^3}}"),
            (FOLTA, CURTIS))


def _prograde(m, point, e):
    low = e["key"].startswith("lpo")
    return (_p(f"{'Low prograde orbits (LoPO)' if low else 'Distant prograde orbits (DPO)'} are planar orbits about the Moon that are traversed, in general, counterclockwise in the rotating frame (Folta et al., Section 4)."
               + (f" The JPL catalogue divides the family into an eastern and a western branch; the {'eastern' if e['key'].endswith('east') else 'western'} one is selected." if low else "")),
            (FOLTA, JPL))


SHAPE = {
    "butterfly": "P2HO1 is also called the butterfly family. Its members have two lobes, one on the L1 side and one on the L2 side of the Moon (Zimovan-Spreen et al. 2022, Section 3).",
    "p2ho2": "The orbits extend in the east–west direction. The family passes through the plane $z=0$ and continues as its mirror image (Zimovan-Spreen et al. 2020, Section 3.1).",
    "p4ho1": "The members combine motion perpendicular to the plane of the primaries with motion within it (Zimovan-Spreen et al. 2022, Section 3).",
    "p4ho2": "The smaller members resemble a near-rectilinear halo orbit with four passages of the Moon in one period (Zimovan-Spreen et al. 2020, Section 3.1).",
    "p6ho1": "This family is not listed in the article; the name follows its convention.",
    "dragonfly": "The name is that of the JPL catalogue. The member of the halo family given here was computed with Halo.",
    "p8v": "The name follows the same convention, with the vertical family of L3 as the originating family.",
    "p6dro": "The name follows the same convention, with the distant retrograde orbits as the originating family. The selected branch is three-dimensional.",
}
SHAPE["p7dro"] = SHAPE["p8dro"] = SHAPE["p6dro"]


def _branch(m, point, e):
    o = e["origin"]
    q = o["multiple"]
    parent = {"halo": "halo orbits of L2", "vertical": "vertical orbits of L3", "dro": "distant retrograde orbits about the Moon"}[o["family"]]
    name = {2: "period-doubling", 4: "period-quadrupling"}.get(q, "period-multiplying")
    rule = ("" if e["key"] == "dragonfly" else
            _p("The name has the form Pm[originating family]n: m is the factor of the period, and n numbers the bifurcations of the same type in the order of increasing perilune radius (Zimovan-Spreen et al. 2020, Section 3.1)."
               if o["family"] == "halo" else
               "The name has the form Pm[originating family], where m is the factor of the period (Zimovan-Spreen et al. 2020, Section 3.1)."))
    return (_p(f"This family originates at a {name} bifurcation of the {parent}.") + rule
            + _eq(rf"Condition for the bifurcation: a pair of eigenvalues of the monodromy matrix of the original orbit is {'equal to $-1$' if q == 2 else rf'$e^{{\pm2\pi i/{q}}}$'} (Bosanac, eqs. 3.12 to 3.14). The new orbits begin with {'twice' if q == 2 else f'{q} times'} its period $T_0$",
                  rf"\nu=\frac{{1}}{{2}}\left(\lambda+\frac{{1}}{{\lambda}}\right)={'-1' if q == 2 else rf'\cos\frac{{2\pi}}{{{q}}}'}\,,\qquad T\rightarrow {q}\,T_0")
            + _eq("Member of the original family at which the branch begins",
                  rf"\begin{{aligned}}C&={o['C']:.5f}\,,\quad T_0={o['T']:.5f}\ \mathrm{{TU}}={_days(m, o['T'])}\ \mathrm{{d}}\\{q}\,T_0&={q * o['T']:.5f}\ \mathrm{{TU}}={_days(m, q * o['T'])}\ \mathrm{{d}}\end{{aligned}}")
            + _p(SHAPE[e["key"]]),
            tuple(s for s in (ZIMOVAN, ZIMOVAN_22 if "2022" in SHAPE[e["key"]] else None, BOSANAC,
                              JPL if e["key"] in ("dragonfly", "butterfly") else None) if s))


def _quasi_halo(m, point, e):
    return (_p(f"Quasi-halo orbits are quasi-periodic: they do not close, but fill a two-dimensional invariant torus about a halo orbit. Together with the planar and vertical Lyapunov orbits, the halo orbits and the Lissajous "
               f"orbits they give the basic structure of the centre manifold of a collinear libration point (Gómez, Masdemont and Simó, Introduction). The torus shown here surrounds a halo orbit of {point}.")
            + _p("The invariant curve of the torus is computed with the method of the tab Quasi-periodic orbits, in which a torus about any selected orbit can be computed and its equations are given."),
            (GOMEZ,))


def _lissajous(m, point, e):
    c = _c(m, point)
    w = np.sqrt((2 - c + np.sqrt(9 * c * c - 8 * c)) / 2)
    return (_p(f"Lissajous orbits are quasi-periodic orbits about a collinear libration point, here {point}. They combine the oscillation in the plane of the primaries with the one perpendicular to it, and fill a two-dimensional "
               "invariant torus.")
            + _eq(rf"Linearised motion without the hyperbolic part (Koon et al., eqs. 6.4.1 to 6.4.3), with the amplitudes $A_x$ and $A_z$ and the phases $\phi$ and $\psi$. At {point}, $c={c:.5f}$",
                  rf"\begin{{aligned}}x-x_L&=-A_x\cos(\omega t+\phi)\\y&=\kappa A_x\sin(\omega t+\phi)\\z&=A_z\sin(\sqrt{{c}}\,t+\psi)\\\omega&={w:.5f}\,,\qquad\sqrt{{c}}={np.sqrt(c):.5f}\end{{aligned}}")
            + _p("The two frequencies are in general incommensurable, so that the trajectory does not close. The tori shown here are computed in the full equations of motion, about a vertical orbit, with the method of the tab "
                 "Quasi-periodic orbits."),
            (KOON, GOMEZ))


LOCAL = {"lyapunov": _lyapunov, "halo-N": _halo(True), "halo-S": _halo(False), "vertical": _vertical, "dro": _dro}
STORED = {"axial1": _axial, "axial2": _axial, "axial3": _axial, "axial4": _w4, "axial5": _w4, "vertical4": _vertical, "vertical5": _vertical,
          "short4": _triangular, "short5": _triangular, "long4": _triangular, "long5": _triangular, "dpo": _prograde, "lpo_east": _prograde, "lpo_west": _prograde,
          "quasihalo": _quasi_halo, "lissajous1": _lissajous, "lissajous2": _lissajous}


def family_html(system, point, key):
    """Text with formulas for the Theory panel."""
    from ..special_orbits import entry, load
    m, stored = S.cr3bp_model(system), key in load()
    e = entry(key) if stored else {"key": key}
    text, sources = (STORED.get(key, _branch) if stored else LOCAL[key])(m, point, e)
    if stored and e["kind"] == "periodic":
        text += _p("The members are stored with their initial states, from the JPL catalogue, and were corrected again." if e["source"].startswith("JPL") else
                   "The members were computed by pseudo-arclength continuation of the branch and are stored with their initial states.")
    return text + _p("Sources: " + "; ".join(sources) + ".")
