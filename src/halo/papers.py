"""Papers whose results Halo computes again: background, equations, steps, figure and comparison.

The text is written for Halo. The equations keep the numbers they have in the paper, in the paper's notation; an
equation without a number is not numbered there. The published values are in `halo.checks` and are compared by
tests/test_checks.py. Formulas are LaTeX between dollar signs; halo.gui.tex sets them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DAY = 86400.0


@dataclass(frozen=True)
class Eq:
    number: str             # as printed in the paper; "" where the paper gives none
    what: str
    tex: str


@dataclass(frozen=True)
class Paper:
    key: str
    short: str              # list entry
    authors: str
    title: str
    where: str              # journal, volume, pages, year
    url: str
    question: str
    background: tuple[str, ...]
    equations: tuple[Eq, ...]
    symbols: tuple[tuple[str, str], ...]
    steps: tuple[str, ...]
    figure: str             # what the figure shows, and which figure of the paper it corresponds to
    further: tuple[str, ...]
    checks: tuple[str, ...] # keys of halo.checks
    page: str               # the page that computes it
    page_note: str          # what the page shows when it opens


_CR3BP_SYMBOLS = (
    (r"$x,\ y,\ z$", "position in the rotating frame of the primaries; unit: the distance between them"),
    (r"$\mu$", "mass ratio: mass of the smaller primary divided by the total mass"),
    (r"$r_1,\ r_2$", r"distances to the larger and to the smaller primary, at $(-\mu,0)$ and $(1-\mu,0)$"),
    ("dots", r"derivatives with respect to time; unit: the orbital period of the primaries divided by $2\pi$"),
)

PAPERS: dict[str, Paper] = {p.key: p for p in (
    Paper(
        key="klmr",
        short="Koon, Lo, Marsden, Ross (2000)",
        authors="W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross",
        title="Heteroclinic connections between periodic orbits and resonance transitions in celestial mechanics",
        where="Chaos 10(2), 427–469 (2000)",
        url="https://doi.org/10.1063/1.166509",
        question="The comet Oterma moved from an orbit outside that of Jupiter to one inside it, and later returned. Which ballistic trajectories of the three-body "
                 "problem permit such a transition?",
        background=(
            "The model is the planar circular restricted three-body problem of the Sun, Jupiter and a comet of negligible mass. The motion has one integral, the Jacobi "
            "integral $C$, whose value determines the region accessible to the comet. If $C$ lies between its values at L3 and L2, the necks of this region at L1 and at L2 are both open, "
            "and transit between the interior region, the Jupiter region and the exterior region is possible.",
            "Each neck contains one unstable periodic orbit for each value of $C$, a Lyapunov orbit. The trajectories that approach the orbit backwards in time form its unstable "
            "manifold, and those that approach it forwards in time form its stable manifold. For the planar problem at a fixed value of $C$, the energy surface is three-dimensional, and the two-dimensional "
            "manifold tubes separate it locally: trajectories inside a tube transit the neck, and those outside do not.",
            "The unstable tube of the L1 orbit and the stable tube of the L2 orbit can intersect in the Jupiter region. A point of the intersection belongs to a "
            "trajectory that departs from the L1 orbit and approaches the L2 orbit asymptotically, which is a heteroclinic connection. The paper computes such connections and "
            "shows how trajectories near the connections can follow admissible sequences of visits to the three regions.",
        ),
        equations=(
            Eq("", "Effective potential (in the text under Eq. 2.3)",
               r"$\Omega(x,y)=\frac{x^2+y^2}{2}+\frac{1-\mu}{r_1}+\frac{\mu}{r_2}+\frac{\mu(1-\mu)}{2}$"),
            Eq("2.4", "Equations of motion", r"$\ddot{x}-2\dot{y}=\Omega_x\,,\qquad \ddot{y}+2\dot{x}=\Omega_y$"),
            Eq("2.5", "Jacobi integral", r"$C(x,y,\dot{x},\dot{y})=-(\dot{x}^2+\dot{y}^2)+2\,\Omega(x,y)=-2E$"),
            Eq("3.3", "Symmetry: the reflection of a trajectory, traversed backwards in time, is a trajectory",
               r"$s:(x,y,\dot{x},\dot{y},t)\rightarrow(x,{-}y,{-}\dot{x},\dot{y},{-}t)$"),
            Eq("", "Surface of section for the tubes (Sec. III E); the remaining velocity component follows from Eq. 2.5, with the plus sign at the first crossing and the minus sign at the second",
               r"$x=1-\mu\,,\qquad \dot{x}=\pm\sqrt{2\,\Omega(1-\mu,y)-C-\dot{y}^2}$"),
        ),
        symbols=_CR3BP_SYMBOLS + (
            (r"$\Omega_x,\ \Omega_y$", r"partial derivatives of $\Omega$"),
            ("$C$", r"in this paper $\Omega$ contains the constant $\mu(1-\mu)/2$. Halo omits it, so that $C_{\mathrm{Halo}}=C_{\mathrm{paper}}-\mu(1-\mu)$"),
            ("$(q,p)$", "the $q$-th crossing of the unstable tube and the $p$-th crossing of the stable tube"),
        ),
        steps=(
            r"For $\mu=0.0009537$ and $C=3.037$, compute the Lyapunov orbits about L1 and L2 by differential correction: an initial state on the $x$-axis with $\dot{x}=0$ is integrated to the "
            r"next crossing and corrected until $\dot{x}$ also vanishes there. By the symmetry of Eq. 3.3, the orbit is then periodic.",
            "Determine the unstable direction of the L1 orbit and the stable direction of the L2 orbit from the eigenvectors of the monodromy matrix, "
            "and displace the states along the orbits by a small distance in these directions.",
            r"Integrate the displaced states of the L1 orbit forwards and those of the L2 orbit backwards in time, and record $y$ and $\dot{y}$ at the crossings of $x=1-\mu$. Each tube yields one closed "
            "curve for each crossing.",
            "Determine the intersections of the curves. The curves of the first crossings do not intersect; those of the second crossings intersect at two points near $y=0.042$. At such a "
            r"point $y$ and $\dot{y}$ agree, and $\dot{x}$ agrees because $C$ is equal: the point belongs to a (2, 2) connection.",
            "Integrate from this point backwards to the L1 orbit and forwards to the L2 orbit to obtain the connection.",
        ),
        figure=r"Top: the section $x=1-\mu$, as in Fig. 22(b) of the paper (Fig. 3.13(b) of the authors' preprint); the rings are the two points read from that figure. Bottom: one of the two "
               "connections around Jupiter, as in Fig. 23 (Fig. 3.14 of the preprint).",
        further=("The paper uses $C=3.03$ for Oterma. A smaller $C$ corresponds to larger Lyapunov orbits. How do the curves on the section change with the amplitude?",
                 "Use the symmetry of Eq. 3.3 to obtain the return connection from L2 to L1 without a further computation."),
        checks=("klmr_2000",),
        page="ConnectionsPage",
        page_note="The connections of the paper, with its mass ratio and Jacobi integral.",
    ),
    Paper(
        key="ross",
        short="Ross, Roberts-Tsoukkas (2025)",
        authors="S. D. Ross and M. Roberts-Tsoukkas",
        title="Stable, low-energy prograde Earth–Moon cycler orbits",
        where="Paper AAS 25-621 (2025)",
        url="",
        question="Do ballistic prograde trajectories exist that encircle the Earth and the Moon repeatedly and are linearly stable?",
        background=(
            "A ballistic cycler is a periodic orbit in the rotating frame, without manoeuvres. "
            "The authors classify these planar periodic orbits using two directed sections.",
            r"During one period, count $k_1$ downward crossings of $y=0$ beyond Earth ($x< -\mu$) and $k_2$ upward crossings beyond the Moon "
            r"($x>1-\mu$). These are the sections $U_1^-$ and $U_2^+$ of Definition 1.",
            "The authors use intersections of the stable and unstable manifold tubes of the L1 Lyapunov orbit to constrain the search. "
            "Overlap on both sides is necessary for a symmetric cycler. They correct candidate orbits and continue each family to find intervals of planar linear stability.",
            r"Table 3 describes the largest planar stable interval found in each family. Its width $\Delta p_m$ is the range of perilune distances across that interval. "
            "The width of a surrounding invariant torus is a separate measure. The Cyclers page also tests vertical stability. It uses a lunar radius of 1,737.4 km for altitude, while the paper uses 1,740 km. Subtracting a constant radius leaves the width unchanged.",
        ),
        equations=(
            Eq("1", "Equations of motion",
               r"$\ddot{x}-2\dot{y}=-\frac{\partial\bar{U}}{\partial x}\,,\qquad \ddot{y}+2\dot{x}=-\frac{\partial\bar{U}}{\partial y}$"),
            Eq("2", "Effective potential", r"$\bar{U}(x,y)=-\frac{1}{2}(x^2+y^2)-\frac{1-\mu}{r_1}-\frac{\mu}{r_2}$"),
            Eq("3", "Jacobi integral", r"$C(x,y,\dot{x},\dot{y})=-2\,\bar{U}(x,y)-(\dot{x}^2+\dot{y}^2)$"),
            Eq("8", "Upper bound of $C$ for a symmetric cycler: the smaller of the values at which the tubes first overlap on the two sides",
               r"$C_{(k_1,k_2)}=\min\left(C^{u_1}_{k_1},\,C^{u_2}_{k_2}\right)$"),
            Eq("11", "Conditions for a perpendicular crossing of the $x$-axis half a period after a perpendicular initial crossing",
               r"$y(t_1)=0\,,\qquad \dot{x}(t_1)=0$"),
            Eq("14", "The second half of the state transition matrix follows from the first",
               r"$\Phi(T,T/2)=G\,\Phi(T/2,0)^{-1}\,G\,,\qquad G=\mathrm{diag}(1,{-}1,{-}1,1)$"),
            Eq("15", r"Stability parameter; the orbit is stable when $|\nu|<1$", r"$\nu=\frac{1}{2}\left(\lambda+\frac{1}{\lambda}\right)$"),
        ),
        symbols=_CR3BP_SYMBOLS + (
            ("$C$", r"without the constant $\mu(1-\mu)$, as in Halo"),
            (r"$T,\ t_1$", "period, and half of it"),
            (r"$\Phi$", "state transition matrix: derivative of the final state with respect to the initial state"),
            (r"$\lambda,\ 1/\lambda$", r"the two eigenvalues of $\Phi(T,0)$ that are not 1"),
        ),
        steps=(
            r"Use the paper's mass ratio $\mu=0.012150584270572$, distance unit 384,400 km and sidereal month 27.321661 days.",
            "Halo loads three previously computed symmetric initial states and half-periods. The paper describes the tube search and continuation in Eqs. 8–16.",
            r"Propagate to half a period, check $y$ and $\dot{x}$ and count directed crossings using symmetry.",
            r"Construct the monodromy matrix using Eq. 14. Evaluate the nontrivial planar pair with Eq. 15 and check $|\nu|<1$.",
            "Plot one period of each orbit. Open Cyclers to explore continuation from the (3,1) example.",
        ),
        figure="The three classes in Fig. 1 overlaid in rotating coordinates. The Code button exports the (3,1) orbit. Halo plots representative orbits without the daily ticks or lunar inset. This example does not reconstruct all the stability intervals in Table 3.",
        further=(r"Open the page and use “Continue family” for the (3,1) orbit: for which range of perilune distances is $|\nu|<1$?",
                 "The period of the (1,1) orbit is 44.75 days. Compare it with 3/2 of the synodic month (29.53 days). What follows for the direction of the Sun at successive perilunes?"),
        checks=(),
        page="CyclersPage",
        page_note="The stable (3,1) cycler.",
    ),
    Paper(
        key="campagnola",
        short="Campagnola, Russell (2010)",
        authors="S. Campagnola and R. P. Russell",
        title="Endgame problem part 1: V-infinity-leveraging technique and the leveraging graph",
        where="J. Guidance, Control, and Dynamics 33(2), 463–475 (2010)",
        url="https://doi.org/10.2514/1.44258",
        question="What is the minimum total $\\Delta V$ of a transfer between orbits about two moons if manoeuvres far from the moons are combined with flybys?",
        background=(
            r"A flyby rotates the velocity relative to a moon, $V_\infty$, and preserves its magnitude. A low insertion $\Delta V$ requires a reduction of $V_\infty$ before the arrival. A small manoeuvre at "
            r"the apse opposite to the encounter, on an orbit that returns to the moon, changes $V_\infty$ by several times its own magnitude. This technique is called "
            r"$V_\infty$ leveraging, and the final phase of a moon tour in which it is applied is called the endgame.",
            "The paper uses the linked-conics model (patched conics with a zero sphere of influence): the moon moves on a circular orbit, and its gravity acts only during an instantaneous flyby. All speeds are divided by the orbital speed of the moon. A single "
            r"function, $\Gamma$, then relates the manoeuvre to the change of $V_\infty$ for every moon and planet.",
            r"The total $\Delta V$ decreases with the size of the steps. In the limit of infinitely many small steps it is an integral over $\Gamma$, which is the theoretical minimum. The direct Hohmann transfer "
            r"provides the upper reference for this comparison. Below a certain $V_\infty$, leveraging requires more $\Delta V$ than a manoeuvre close to the moon, so that the "
            "remaining change is part of the orbit insertion.",
        ),
        equations=(
            Eq("1", "Periapsis speed of a hyperbola", r"$V_\pi=\sqrt{V_\infty^2+2V_c^2}$"),
            Eq("", "Function $\\Gamma$; upper signs for exterior leveraging (manoeuvre outside the orbit of the moon), lower signs for interior leveraging",
               r"$\Gamma(V_{\infty L})=\pm(r_A-V_A)=V_{\infty L}\,\frac{V_{\infty L}^3\pm3V_{\infty L}^2-V_{\infty L}\mp7}{V_{\infty L}^3\pm3V_{\infty L}^2+V_{\infty L}\mp1}$"),
            Eq("4", r"Larger $V_\infty$ as a function of the smaller one for a single manoeuvre",
               r"$V_{\infty H}=\sqrt{V_{\infty L}^2+\Delta V_{AB}^2+2\,\Delta V_{AB}\,\Gamma}$"),
            Eq("9", r"Leveraging is efficient for $V_\infty$ above the root of this function",
               r"$f(V_\pi)=\Gamma\left(V_\infty(V_\pi;V_c)\right)-V_\pi=0$"),
            Eq("12", r"Minimum $\Delta V$ for a change of $V_\infty$: limit of infinitely many small manoeuvres",
               r"$\Delta V_{\min}(V_{\infty L},V_{\infty H})=\int_{V_{\infty L}}^{V_{\infty H}}\frac{V_\infty}{\Gamma(V_\infty)}\,dV_\infty$"),
            Eq("14", r"Maximum $\Delta V$: a single manoeuvre", r"$\Delta V_{\max}=-\Gamma+\sqrt{\Gamma^2+(V_{\infty H}^2-V_{\infty L}^2)}$"),
            Eq("15", r"$V_\infty$ of the Hohmann transfer at the inner moon M1 and at the outer moon M2",
               r"$V^{(h)}_{\infty M1}=\sqrt{\frac{2a_{M2}}{1+a_{M2}}}-1\,,\qquad V^{(h)}_{\infty M2}=1-\sqrt{\frac{2a_{M1}}{a_{M1}+1}}$"),
            Eq("16", "$\\Delta V$ at each of the two moons: escape or capture, and leveraging",
               r"$\Delta V_{Mi}=\bar{V}_\pi-V_c+\int_{\bar{V}_\infty}^{V^{(h)}_{\infty Mi}}\frac{V_\infty}{\Gamma}\,dV_\infty$"),
        ),
        symbols=(
            (r"$V_{\infty L},\ V_{\infty H}$", "the smaller and the larger speed relative to the moon, divided by the speed of the moon"),
            (r"$r_A,\ V_A$", "distance from the planet and speed at the apse opposite to the encounter, where the manoeuvre is performed"),
            ("$V_c$", "speed of the circular orbit about the moon"),
            (r"$V_\pi$", "periapsis speed relative to the moon; a bar denotes the root of Eq. 9"),
            (r"$a_{M1},\ a_{M2}$", "semi-major axis of the orbit of the other moon, divided by that of the moon in question"),
        ),
        steps=(
            "Use the semi-major axes, the orbital speeds and the $GM$ of the moons from Table A2 of the paper, and circular orbits at an altitude of 100 km (Titan: 1,500 km).",
            r"For each moon solve Eq. 9 for the $V_\infty$ below which leveraging is not efficient.",
            r"Compute the $V_\infty$ of the Hohmann transfer between the two moons, Eq. 15.",
            "Integrate Eq. 12 between the two values and add the $\\Delta V$ of escape or capture (Eq. 16). The sum over both moons is the minimum.",
            r"Compute the $\Delta V$ of escape and capture for the Hohmann $V_\infty$ directly, which yields the maximum.",
        ),
        figure=r"Top: minimum $\Delta V$ from Ganymede to Europa for given $V_\infty$ at the two moons, in km/s, as in Fig. 14 of the paper. Bottom: minimum and maximum "
               "$\\Delta V$ of the transfers of Table 1; the rings are the printed values.",
        further=("Open Moon tours with a tour that ends at Europa and compare its total $\\Delta V$ with the minimum of the paper.",
                 "The time of flight does not appear in Eq. 12. Which quantity diverges in the limit of small steps?"),
        checks=("campagnola_costs", "campagnola_europa"),
        page="MoonToursPage",
        page_note="V-infinity leveraging at Europa.",
    ),
    Paper(
        key="zimovan",
        short="Zimovan-Spreen, Howell, Davis (2020)",
        authors="E. M. Zimovan-Spreen, K. C. Howell and D. C. Davis",
        title="Near rectilinear halo orbits and nearby higher-period dynamical structures: orbital stability and resonance properties",
        where="Celestial Mechanics and Dynamical Astronomy 132, 28 (2020)",
        url="https://doi.org/10.1007/s10569-020-09968-2",
        question="The orbit selected for the Gateway station belongs to the L2 halo family and has a low perilune. Which members of the family have favourable stability properties, and "
                 "which of them avoid long eclipses?",
        background=(
            "The halo orbits about the Earth–Moon libration point L2 form a family that bifurcates from the planar Lyapunov orbits and approaches "
            "the Moon. The large members are strongly unstable. Close to the Moon, the family contains a range of members that are stable or nearly stable, with stability indices from 1 to 1.69: the "
            "near-rectilinear halo orbits.",
            r"The linear stability follows from the monodromy matrix. Two of its six eigenvalues are equal to 1. The others form two reciprocal pairs $\lambda,\ 1/\lambda$, "
            r"and each pair defines one index $\nu$. The near-rectilinear range lies between the first and the third change of stability along the family.",
            "A suitable initial epoch and a synodic resonance can help avoid eclipses by the Earth and the Moon. In a synodic resonance, an integer number of revolutions corresponds to an "
            "integer number of synodic months (29.5 days). The orbit with nine revolutions in two months, 9:2, is the one selected for the Gateway; the paper also studies the 4:1 orbit, with four revolutions in one "
            "month.",
        ),
        equations=(
            Eq("1", "Equations of motion",
               r"$\ddot{x}-2\dot{y}=\frac{\partial U}{\partial x}\,,\qquad \ddot{y}+2\dot{x}=\frac{\partial U}{\partial y}\,,\qquad \ddot{z}=\frac{\partial U}{\partial z}$"),
            Eq("", "Pseudo-potential (in the text under Eq. 1)", r"$U=\frac{1}{2}(x^2+y^2)+\frac{1-\mu}{d}+\frac{\mu}{r}$"),
            Eq("", "Jacobi constant (in the text under Eq. 1)", r"$JC=2U-\dot{x}^2-\dot{y}^2-\dot{z}^2$"),
            Eq("3", "Stability index; an orbit is stable when both indices are 1",
               r"$\nu_i=\frac{1}{2}\left(\|\lambda_i\|+\frac{1}{\|\lambda_i\|}\right)$"),
            Eq("4", r"Time constant of the growth of a perturbation. The number of revolutions in which it grows by the factor $e$ is $1/|\mathrm{Re}(\ln\lambda_{\max})|$; "
               r"the paper also divides by the period, in the unit of time of the three-body problem",
               r"$\tau=\frac{1}{\left|\mathrm{Re}\left(\ln\lambda_{\max}\right)\right|}\,\frac{1}{P}$"),
            Eq("", "Period of an orbit with $p$ revolutions in $q$ synodic months", r"$P=\frac{q}{p}\,P_{syn}\,,\qquad P_{syn}\approx29.5\ \mathrm{days}$"),
        ),
        symbols=((r"$d,\ r$", "distances to the Earth and to the Moon"),) + _CR3BP_SYMBOLS[:2] + (
            (r"$\lambda_i$", r"eigenvalues of $\Phi(t+P,t)$, the state transition matrix over one period"),
            ("$P$", "period of the orbit"),
        ),
        steps=(
            "Select an initial approximation of a halo orbit close to the bifurcation from the Lyapunov orbits about L2, and correct it so that both intersections with the "
            "$xz$-plane, at the initial time and half a period later, are perpendicular.",
            "Continue the family towards the Moon.",
            "For each member compute the perilune distance, the period and the two indices of Eq. 3.",
            "Determine the largest index of the near-rectilinear range and the index of the first member of the family.",
            "Determine the members with the periods 2/9 and 1/4 of 29.5 days.",
        ),
        figure="Top: the two stability indices along the family, as in Fig. 2(b) of the paper; negative values correspond to negative eigenvalues, for which the paper shows the modulus. Bottom: "
               "the 9:2 and the 4:1 orbit in the $yz$-plane, which is perpendicular to the Earth–Moon line.",
        further=("The near-rectilinear orbits have perilune distances between about 1,800 and 17,400 km. What is the index immediately outside this range?",
                 "Open the page, select the 9:2 orbit and correct it in the ephemeris model. What is the maximum distance from the orbit of the CR3BP?"),
        checks=("zimovan_2020",),
        page="CR3BPPage",
        page_note="The southern L2 halo family, with the 9:2 orbit selected.",
    ),
    Paper(
        key="broucke",
        short="Broucke (1968)",
        authors="R. A. Broucke",
        title="Periodic orbits in the restricted three-body problem with Earth–Moon masses",
        where="JPL Technical Report 32-1168 (1968)",
        url="",
        question="Which planar periodic orbits exist in the Earth–Moon system, how are they organised in families, and which of them are linearly stable?",
        background=(
            "Broucke computed several thousand periodic orbits, classified them into families and published the initial values of many of them. "
            "The tables serve as a reference: an orbit integrated from the printed initial values has to be periodic.",
            r"The linearised equations of motion at L1 have an analytical solution, with components proportional to $e^{\pm\alpha t}$ and with "
            r"elliptic oscillations of the period $2\pi/\beta$. The family G originates from these ellipses and consists of the Lyapunov orbits about L1.",
            "The family C originates from small retrograde circular orbits about the Moon. Its larger members are known today as distant retrograde orbits, the type flown by Artemis I. Orbit 116, "
            "which is compared here, encircles the Earth as well and is unstable.",
        ),
        equations=(
            Eq("8", "Distances to the primaries", r"$r_1^2=(x-x_1)^2+y^2\,,\qquad r_2^2=(x-x_2)^2+y^2$"),
            Eq("9", "Equations of motion",
               r"$\frac{d^2x}{dt^2}-2\frac{dy}{dt}-x=-\frac{\partial V}{\partial x}\,,\qquad \frac{d^2y}{dt^2}+2\frac{dx}{dt}-y=-\frac{\partial V}{\partial y}$"),
            Eq("5", "Gravitational potential of the primaries", r"$V=-\frac{1-\mu}{r_1}-\frac{\mu}{r_2}$"),
            Eq("47", "Energy, conserved; the Jacobi constant of Halo is $C=-2E$",
               r"$E=\frac{1}{2}(\dot{x}^2+\dot{y}^2)-\frac{1}{2}(x^2+y^2)-\frac{1-\mu}{r_1}-\frac{\mu}{r_2}$"),
            Eq("", "Characteristic equation of the linear motion at L1 (printed with these numbers in Sec. V.A)",
               r"$s^4-3.14775777\,s^2-46.85106249=0\,,\qquad s=\pm\alpha,\ \pm i\beta$"),
            Eq("", "Stability index from the monodromy matrix $R(T)$ (Sec. IV); the orbit is stable when $|k|<2$",
               r"$k=\lambda+\frac{1}{\lambda}=\mathrm{trace}\,R(T)-2$"),
        ),
        symbols=(
            (r"$x_1,\ x_2$", r"positions of the Earth ($-\mu$) and of the Moon ($1-\mu$) on the $x$-axis"),
            (r"$\mu$", "0.012155099 for L1 in the text, 0.012155092 for the three lines of the tables used here"),
            ("$R(T)$", r"state transition matrix over one period $T$, of the planar motion: $4\times4$"),
            (r"$\lambda,\ 1/\lambda$", "its two eigenvalues that are not 1"),
        ),
        steps=(
            r"Compute L1 and the second derivatives of the potential there, and solve the characteristic equation, which yields $\alpha$, $\beta$, the period $2\pi/\beta$ and the axis ratio of the infinitesimal ellipses.",
            r"Select an entry of a table: $x_0$, $\dot{y}_0$, half period, and the number $N$ of crossings of the $x$-axis in half a period. Integrate from $(x_0,0,0,\dot{y}_0)$ to the "
            "$N$-th crossing: the first for the two orbits of family G, the second for orbit 116.",
            r"Correct $\dot{y}_0$ until $\dot{x}$ vanishes at this crossing. By symmetry the orbit is then periodic. The corrected speed is compared with the printed one.",
            "Integrate the state transition matrix over one period and compute $k$.",
        ),
        figure="The two orbits of family G about L1 and the orbit of family C that are compared in the table.",
        further=(r"Halo writes the stability index as $\nu=k/2$. Which values of $\nu$ are stable?",
                 "Open the page and look at the family about L1. Does the stability index increase or decrease with the amplitude?"),
        checks=("broucke_1968",),
        page="CR3BPPage",
        page_note="The Lyapunov family about L1, Broucke's family G.",
    ),
)}


# ------------------------------------------------------------------------------- figures, as plain data
def _line(x, y, name="", color=0, width=1.6, dash=False):
    return dict(x=np.asarray(x, float), y=np.asarray(y, float), name=name, color=color, width=width, dash=dash)


def _points(x, y, name="", color=0, symbol="o", size=8):
    return dict(x=np.atleast_1d(np.asarray(x, float)), y=np.atleast_1d(np.asarray(y, float)), name=name, color=color, symbol=symbol, size=size)


def _plot(title, xlabel, ylabel, lines=(), points=(), texts=(), equal=False, **kw):
    """Colours are names: see COLORS in gui/papers_page.py."""
    return dict(title=title, xlabel=xlabel, ylabel=ylabel, lines=list(lines), points=list(points), texts=list(texts), equal=equal, **kw)


def _klmr(progress):
    from . import manifold_links as ML
    from .checks import klmr_reference
    from .models import CR3BP
    ref = klmr_reference()
    mu, s = ref["mu"], CR3BP.system("sun-jupiter")
    m = CR3BP(mu=mu, lstar=s.lstar, tstar=s.tstar, primaries=s.primaries)
    C = m.klmr_to_halo_jacobi(ref["C_klmr"])
    progress("computing the Lyapunov orbits about L1 and L2")
    a, b = ML.lyapunov(m, "L1", C=C), ML.lyapunov(m, "L2", C=C)
    progress("computing the tubes and their section")
    res = ML.connect(a, b, realm="secondary", n=300, max_crossings=2)
    lines = []
    for key, name, color in (((1, "u"), "unstable tube of L1, 1st crossing", "unstable"), ((2, "u"), "2nd crossing", "unstable"),
                             ((1, "s"), "stable tube of L2, 1st crossing", "stable"), ((2, "s"), "2nd crossing", "stable")):
        X = res["cuts"][key][1]
        X = X[np.isfinite(X).all(axis=1)]
        lines.append(_line(np.r_[X[:, 1], X[:1, 1]], np.r_[X[:, 4], X[:1, 4]], name, color, 1.8, dash=key[0] == 1))
    c = [q for q in res["connections"] if (q.k_u, q.k_s) == (2, 2)]
    y = np.array([q.x_patch_a[[1, 4]] for q in c])
    pub = np.array(ref["digitised"]["points"])
    sec = _plot("Section x = 1 − μ", "y", "ẏ", lines,
                [_points(y[:, 0], y[:, 1], "connections (2, 2)", "path", "o", 9), _points(pub[:, 0], pub[:, 1], "read from Fig. 22(b)", "published", "ring", 13)])
    A, B = c[0].arcs(1500)
    oa, ob = a.states(400).x, b.states(400).x
    way = _plot("One of the connections", "x", "y",
                [_line(np.r_[A.x[:, 0], B.x[::-1, 0]], np.r_[A.x[:, 1], B.x[::-1, 1]], "connection", "path", 1.4),
                 _line(oa[:, 0], oa[:, 1], "L1 Lyapunov orbit", "unstable", 2.0), _line(ob[:, 0], ob[:, 1], "L2 Lyapunov orbit", "stable", 2.0)],
                [_points(1 - mu, 0, "Jupiter", "jupiter", "o", 9)], equal=True)
    return [sec, way], dict(connection=dict(kind="one system", res=res, po_a=a, po_b=b, model=m, names=("L1 Lyapunov", "L2 Lyapunov"), index=res["connections"].index(c[0])))


def _states(m, x0, period, n=3000):
    from .propagate import propagate
    return propagate(m, np.asarray(x0, float), 0.0, float(period), t_eval=np.linspace(0.0, float(period), n)).x


def _ross(progress):
    from .discovery import ross_benchmark
    lines, best = [], None
    for i, k in enumerate(((1, 1), (2, 1), (3, 1))):
        progress(f"computing the ({k[0]},{k[1]}) orbit")
        o = ross_benchmark(k)
        x = _states(o.model, o.state, o.period, 4000)
        lines.append(_line(x[:, 0], x[:, 1], f"({k[0]},{k[1]}), {o.period_days:.2f} days", i, 1.5))
        best = o
    mu = best.model.mu
    return [_plot("Planar-stable prograde cyclers, rotating frame", "x", "y", lines,
                  [_points(-mu, 0, "Earth", "earth", "o", 12), _points(1 - mu, 0, "Moon", "moon", "o", 7)], equal=True)
            ], dict(orbit=dict(model=best.model, x0=best.state, period=best.period, title="A planar-stable (3,1) cycler in the model of Ross and Roberts-Tsoukkas"))


def _campagnola(progress):
    from . import endgame as E
    progress("integrating Eq. 12")
    eu, ga = E.TABLE_A2["Europa"], E.TABLE_A2["Ganymede"]
    ratio = ga.a / eu.a
    vh_e, vh_g = np.sqrt(2 * ratio / (1 + ratio)) - 1, 1 - np.sqrt(2 / ratio / (1 / ratio + 1))      # Eq. (15)

    def cost(moon, vh, ext):
        """Least cost [km/s] at one moon against v_inf [km/s]; nothing above the Hohmann value."""
        v = np.linspace(0.0, vh, 240)
        return v * moon.v, np.array([E.dv_min(q, vh, ext) if q < vh else 0.0 for q in v]) * moon.v
    (ve, ce), (vg, cg) = cost(eu, vh_e, True), cost(ga, vh_g, False)
    lines, texts = [], []
    for lev in np.arange(0.02, ce[0] + cg[0], 0.04):
        need = lev - ce                                             # what is left for Ganymede
        ok = (need >= 0) & (need <= cg[0])
        x, y = ve[ok], np.interp(need[ok], cg[::-1], vg[::-1])
        if len(x) > 3:
            lines.append(_line(x, y, "", 0, 1.3))
            texts.append((float(x[len(x) // 2]), float(y[len(y) // 2]), f"{lev:.2f}"))
    contour = _plot("Ganymede to Europa, least cost [km/s]", "V∞ at Europa [km/s]", "V∞ at Ganymede [km/s]", lines, texts=texts)
    names, lo, hi = [], [], []
    for (a, b) in E.TABLE_1:
        c = E.transfer_costs(E.TABLE_A2[a], E.TABLE_A2[b])
        names.append(f"{a} to {b}")
        lo.append(c["dv_min"])
        hi.append(c["dv_max"])
    n = np.arange(len(names))
    pub = np.array([v[:2] for v in E.TABLE_1.values()])
    table = _plot("Transfers of Table 1", "Cost [km/s]", "", [], [
        _points(lo, n, "least", 0, "o", 9), _points(hi, n, "largest", 1, "o", 9),
        _points(np.r_[pub[:, 0], pub[:, 1]], np.r_[n, n], "printed", "published", "ring", 14)], ticks=names)
    return [contour, table], dict(moons=("Ganymede", "Europa"))


def _zimovan(progress):
    from .checks import zimovan_family
    progress("following the L2 halo family towards the Moon")
    f = zimovan_family()
    m, rp, nu = f["model"], f["rp"], f["nu"]
    use = (rp < 20000) & (rp > 1800)
    ind = _plot("Stability indices along the family", "closest distance to the Moon's centre [km]", "stability index", [
        _line(rp[use], nu[use, 0], "first index", 0, 2.0), _line(rp[use], nu[use, 1], "second index", 1, 2.0),
        _line([1800, 20000], [1, 1], "", "muted", 1.0, True), _line([1800, 20000], [-1, -1], "limits of stability", "muted", 1.0, True)])
    orbits, lines = {}, []
    for i, (name, per) in enumerate((("9:2", 29.5 * 2 / 9), ("4:1", 29.5 / 4))):
        o = min((q for q, r in zip(f["orbits"], rp) if 1700 < r < 17000), key=lambda q: abs(q.period * m.tstar / DAY - per))
        orbits[name] = o
        x = o.states(1500).x
        south = -np.sign(x[np.argmax(abs(x[:, 2])), 2])                  # the family is computed on either side of the plane; the paper shows the southern one
        lines.append(_line(x[:, 1] * m.lstar, south * x[:, 2] * m.lstar, f"{name} orbit", i, 1.8))
    side = _plot("The two orbits in the yz-plane", "y [km]", "z [km]", lines, [_points(0, 0, "Moon", "moon", "o", 8)], equal=True)
    o = orbits["9:2"]
    return [ind, side], dict(orbit=dict(model=m, x0=o.x0, period=o.period, title="The 9:2 near-rectilinear halo orbit"))


def _broucke(progress):
    from .checks import BROUCKE_LINES, broucke_model, broucke_orbit
    m, lines, first = broucke_model(), [], None
    for i, row in enumerate(BROUCKE_LINES):
        progress(f"correcting the {row[0]}")
        o = broucke_orbit(m, row)
        x = o.states(1200).x
        lines.append(_line(x[:, 0], x[:, 1], row[0], i, 1.8))
        first = first or o
    return [_plot("Three orbits of the tables", "x", "y", lines, [
        _points(m.lagrange_points()["L1"][0], 0, "L1", "published", "ring", 14), _points(-m.mu, 0, "Earth", "earth", "o", 12), _points(1 - m.mu, 0, "Moon", "moon", "o", 8)], equal=True)
            ], dict(orbit=dict(model=m, x0=first.x0, period=first.period, title="Orbit 17 of Broucke's family G"))


FIGURES = dict(klmr=_klmr, ross=_ross, campagnola=_campagnola, zimovan=_zimovan, broucke=_broucke)


def compute(key: str, progress=lambda msg: None) -> dict:
    """The figure and the comparison of one paper: dict(key, plots, rows, code). `code` holds what the scripts of
    the Code button need."""
    from . import checks
    plots, code = FIGURES[key](progress)
    rows = []
    for c in PAPERS[key].checks:
        progress(f"comparing: {checks.CHECKS[c].title}")
        rows += checks.run(c)
    return dict(key=key, plots=plots, rows=rows, code=code)
