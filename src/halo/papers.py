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
    (r"$x,\ y,\ z$", "position in the frame that turns with the two bodies; unit: the distance between them"),
    (r"$\mu$", "mass of the smaller body divided by the mass of both"),
    (r"$r_1,\ r_2$", r"distances to the larger and to the smaller body, at $(-\mu,0)$ and $(1-\mu,0)$"),
    ("dots", r"derivatives with respect to time; unit: the period of the two bodies divided by $2\pi$"),
)

PAPERS: dict[str, Paper] = {p.key: p for p in (
    Paper(
        key="klmr",
        short="Koon, Lo, Marsden, Ross (2000)",
        authors="W. S. Koon, M. W. Lo, J. E. Marsden and S. D. Ross",
        title="Heteroclinic connections between periodic orbits and resonance transitions in celestial mechanics",
        where="Chaos 10(2), 427–469 (2000)",
        url="https://doi.org/10.1063/1.166509",
        question="The comet Oterma moved from an orbit outside Jupiter's to one inside it, and later back. Which paths of the three-body problem "
                 "make such a change possible without any thrust?",
        background=(
            "The model is the Sun, Jupiter and a comet without mass, all in one plane. Jupiter moves on a circle. The motion then has one conserved "
            "quantity, the Jacobi integral $C$, and $C$ decides where the comet can go. If $C$ lies between its values at L3 and L2, two necks are open, one "
            "at L1 and one at L2, and the comet can pass from the inside of Jupiter's orbit to the region around Jupiter and on to the outside.",
            "In each neck there is one unstable periodic orbit for each $C$, a Lyapunov orbit. The trajectories that leave it form a surface, the unstable "
            "manifold; those that approach it form the stable manifold. In the plane and at one value of $C$ the motion has three dimensions, so these two-dimensional "
            "tubes have an inside and an outside. A comet inside the tube goes through the neck; a comet outside turns back.",
            "The unstable tube of the L1 orbit and the stable tube of the L2 orbit can meet near Jupiter. A point that lies on both belongs to a "
            "trajectory that leaves the L1 orbit and approaches the L2 orbit: a heteroclinic connection. The paper computes such connections and "
            "shows how trajectories near the connections can follow admissible sequences of visits to the three regions.",
        ),
        equations=(
            Eq("", "Effective potential (in the text under Eq. 2.3)",
               r"$\Omega(x,y)=\frac{x^2+y^2}{2}+\frac{1-\mu}{r_1}+\frac{\mu}{r_2}+\frac{\mu(1-\mu)}{2}$"),
            Eq("2.4", "Equations of motion", r"$\ddot{x}-2\dot{y}=\Omega_x\,,\qquad \ddot{y}+2\dot{x}=\Omega_y$"),
            Eq("2.5", "Jacobi integral", r"$C(x,y,\dot{x},\dot{y})=-(\dot{x}^2+\dot{y}^2)+2\,\Omega(x,y)=-2E$"),
            Eq("3.3", "Symmetry: the mirror image of a trajectory, flown backwards, is a trajectory",
               r"$s:(x,y,\dot{x},\dot{y},t)\rightarrow(x,{-}y,{-}\dot{x},\dot{y},{-}t)$"),
            Eq("", "The section on which the tubes are compared (Sec. III E); the last velocity follows from Eq. 2.5, with plus at the first crossing and minus at the second",
               r"$x=1-\mu\,,\qquad \dot{x}=\pm\sqrt{2\,\Omega(1-\mu,y)-C-\dot{y}^2}$"),
        ),
        symbols=_CR3BP_SYMBOLS + (
            (r"$\Omega_x,\ \Omega_y$", r"partial derivatives of $\Omega$"),
            ("$C$", r"in this paper $\Omega$ contains the constant $\mu(1-\mu)/2$. Halo leaves it out, so $C_{\mathrm{Halo}}=C_{\mathrm{paper}}-\mu(1-\mu)$"),
            ("$(q,p)$", "the $q$-th crossing of the unstable tube and the $p$-th crossing of the stable tube"),
        ),
        steps=(
            r"Take $\mu=0.0009537$ and $C=3.037$. Compute the Lyapunov orbits about L1 and L2 at this $C$: guess a start on the $x$-axis with $\dot{x}=0$, integrate to the "
            r"next crossing, and correct the start until $\dot{x}$ is zero there too. By Eq. 3.3 the orbit then closes.",
            "Find the unstable direction of the L1 orbit and the stable direction of the L2 orbit from the eigenvectors of the state transition matrix over "
            "one period. Step a small distance along them at many points of the orbits.",
            r"Integrate the L1 points forwards and the L2 points backwards and note $y$ and $\dot{y}$ whenever they cross $x=1-\mu$ next to Jupiter. Each tube gives one closed "
            "curve for each crossing.",
            "Look for points where the curves meet. The first crossings do not meet; the second ones do, at two points near $y=0.042$. At such a "
            r"point $y$, $\dot{y}$ and, because $C$ is the same, $\dot{x}$ agree: this is a (2, 2) connection.",
            "Integrate from the point backwards to the L1 orbit and forwards to the L2 orbit to draw the connection.",
        ),
        figure=r"Top: the section $x=1-\mu$, as in Fig. 22(b) of the paper (Fig. 3.13(b) of the authors' preprint); the rings are the two points read from that figure. Bottom: one of the two "
               "connections around Jupiter, as in Fig. 23 (Fig. 3.14 of the preprint).",
        further=("The paper uses $C=3.03$ for Oterma. A lower $C$ means larger orbits: how do the curves on the section change when you raise the size?",
                 "Use the symmetry of Eq. 3.3 to get the way back from L2 to L1 without a new computation."),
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
        question="Can a spacecraft go round the Earth, then round the Moon, and come back again and again without thrust, in the direction in which the Moon "
                 "moves, and on an orbit that is stable?",
        background=(
            "In the rotating frame, a ballistic cycler returns to its initial position and velocity without thrust. "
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
            Eq("11", "Start at a right angle to the $x$-axis; half a period later the orbit must cross it at a right angle again",
               r"$y(t_1)=0\,,\qquad \dot{x}(t_1)=0$"),
            Eq("14", "The second half of the state transition matrix follows from the first",
               r"$\Phi(T,T/2)=G\,\Phi(T/2,0)^{-1}\,G\,,\qquad G=\mathrm{diag}(1,{-}1,{-}1,1)$"),
            Eq("15", r"Stability parameter; the orbit is stable when $|\nu|<1$", r"$\nu=\frac{1}{2}\left(\lambda+\frac{1}{\lambda}\right)$"),
        ),
        symbols=_CR3BP_SYMBOLS + (
            ("$C$", r"without the constant $\mu(1-\mu)$, as in Halo"),
            (r"$T,\ t_1$", "period, and half of it"),
            (r"$\Phi$", "state transition matrix: how a small change of the start changes the state later"),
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
        further=(r"Open the page and use “Continue family” for the (3,1) orbit: between which closest distances to the Moon is $|\nu|<1$?",
                 "The period of the (1,1) orbit is 44.75 days. Compare it with 3/2 of the synodic month (29.53 days). What does this mean for the lighting?"),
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
        question="A spacecraft has to go from an orbit about one moon to an orbit about another. What is the minimum total velocity change if small burns "
                 "far from the moon are combined with flybys?",
        background=(
            r"A flyby turns the velocity relative to a moon, $V_\infty$, but does not change its size. To arrive at a moon slowly, $V_\infty$ must become smaller. A small burn at "
            r"the apse opposite to the encounter, on an orbit that returns to the moon, does this: it changes $V_\infty$ by several times the size of the burn. This is "
            r"$V_\infty$ leveraging, and the last part of a moon tour, where it is used, is called the endgame.",
            "The paper uses the simplest model: the moon moves on a circle, and its gravity acts only during the flyby, which takes no time. All speeds are divided by the speed of the moon. One "
            r"function, $\Gamma$, then describes the gain of the burn for every moon and planet.",
            r"The smaller the steps, the less they cost. In the limit of many small steps the cost is an integral over $\Gamma$: the theoretical minimum. The direct Hohmann transfer "
            r"provides the upper cost reference for this comparison. Below a certain $V_\infty$, leveraging costs more than burning close to the moon, so the "
            "last part is done by the orbit insertion.",
        ),
        equations=(
            Eq("1", "Speed at the closest point of a hyperbola", r"$V_\pi=\sqrt{V_\infty^2+2V_c^2}$"),
            Eq("", "Gain function; upper signs when the burn is outside the moon's orbit, lower signs when it is inside",
               r"$\Gamma(V_{\infty L})=\pm(r_A-V_A)=V_{\infty L}\,\frac{V_{\infty L}^3\pm3V_{\infty L}^2-V_{\infty L}\mp7}{V_{\infty L}^3\pm3V_{\infty L}^2+V_{\infty L}\mp1}$"),
            Eq("4", r"Large $V_\infty$ after one burn that starts from the small one",
               r"$V_{\infty H}=\sqrt{V_{\infty L}^2+\Delta V_{AB}^2+2\,\Delta V_{AB}\,\Gamma}$"),
            Eq("9", r"Leveraging pays as long as $V_\infty$ is above the root of this function",
               r"$f(V_\pi)=\Gamma\left(V_\infty(V_\pi;V_c)\right)-V_\pi=0$"),
            Eq("12", r"Least cost of a change of $V_\infty$: many small burns",
               r"$\Delta V_{\min}(V_{\infty L},V_{\infty H})=\int_{V_{\infty L}}^{V_{\infty H}}\frac{V_\infty}{\Gamma(V_\infty)}\,dV_\infty$"),
            Eq("14", "Largest cost: one burn", r"$\Delta V_{\max}=-\Gamma+\sqrt{\Gamma^2+(V_{\infty H}^2-V_{\infty L}^2)}$"),
            Eq("15", r"$V_\infty$ of the Hohmann transfer at the inner moon M1 and at the outer moon M2",
               r"$V^{(h)}_{\infty M1}=\sqrt{\frac{2a_{M2}}{1+a_{M2}}}-1\,,\qquad V^{(h)}_{\infty M2}=1-\sqrt{\frac{2a_{M1}}{a_{M1}+1}}$"),
            Eq("16", "Cost at each of the two moons: escape or capture, plus leveraging",
               r"$\Delta V_{Mi}=\bar{V}_\pi-V_c+\int_{\bar{V}_\infty}^{V^{(h)}_{\infty Mi}}\frac{V_\infty}{\Gamma}\,dV_\infty$"),
        ),
        symbols=(
            (r"$V_{\infty L},\ V_{\infty H}$", "the smaller and the larger speed relative to the moon, divided by the speed of the moon"),
            (r"$r_A,\ V_A$", "distance from the planet and speed at the apse opposite to the encounter, where the burn is made"),
            ("$V_c$", "speed of the circular orbit about the moon"),
            (r"$V_\pi$", "speed at the closest point to the moon; a bar marks the root of Eq. 9"),
            (r"$a_{M1},\ a_{M2}$", "size of the orbit of the other moon, divided by that of the moon in question"),
        ),
        steps=(
            "Take the size of the moons' orbits, their speeds and their $GM$ from Table A2 of the paper, and circular orbits 100 km high (Titan: 1,500 km).",
            r"For each moon solve Eq. 9 for the $V_\infty$ below which leveraging does not pay.",
            r"Compute the $V_\infty$ of the Hohmann transfer between the two moons, Eq. 15.",
            "Integrate Eq. 12 between the two and add the escape or capture burn: Eq. 16. The sum over both moons is the minimum.",
            r"Compute the escape and capture burns for the Hohmann $V_\infty$ directly: the maximum.",
        ),
        figure=r"Top: least cost from Ganymede to Europa for given $V_\infty$ at the two moons, in km/s, as in Fig. 14 of the paper. Bottom: least and largest "
               "cost of the transfers of Table 1; the rings are the printed values.",
        further=("Open Moon tours with a tour that ends at Europa and compare its total cost with the minimum of the paper.",
                 "Eq. 12 has no flight time in it. What grows without limit when the steps become smaller and smaller?"),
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
        question="NASA chose a halo orbit about L2 that passes close to the Moon for its Gateway station. Which orbits of the family are stable enough, and "
                 "which of them avoid long eclipses?",
        background=(
            "Halo orbits about the Earth–Moon point L2 form a family. It starts at a planar Lyapunov orbit, leaves the plane, and comes closer and closer to "
            "the Moon. The large members are very unstable. Near the Moon there is a part of the family where a small error hardly grows: these members are the "
            "near-rectilinear halo orbits.",
            r"The stability follows from the state transition matrix over one period. Two of its six eigenvalues are 1. The others come in two pairs $\lambda,\ 1/\lambda$, "
            r"and each pair gives one index $\nu$. The near-rectilinear part lies between the first and the third change of stability along the family.",
            "A suitable starting epoch and a synodic resonance can help avoid Earth and Moon eclipses. In a synodic resonance, a whole number of orbits takes a "
            "whole number of synodic months (29.5 days). The orbit with nine turns in two months, 9:2, is the one chosen for the Gateway; the paper also studies the one with four turns in one "
            "month, 4:1.",
        ),
        equations=(
            Eq("1", "Equations of motion",
               r"$\ddot{x}-2\dot{y}=\frac{\partial U}{\partial x}\,,\qquad \ddot{y}+2\dot{x}=\frac{\partial U}{\partial y}\,,\qquad \ddot{z}=\frac{\partial U}{\partial z}$"),
            Eq("", "Pseudo-potential (in the text under Eq. 1)", r"$U=\frac{1}{2}(x^2+y^2)+\frac{1-\mu}{d}+\frac{\mu}{r}$"),
            Eq("", "Jacobi constant (in the text under Eq. 1)", r"$JC=2U-\dot{x}^2-\dot{y}^2-\dot{z}^2$"),
            Eq("3", "Stability index; an orbit is stable when both indices are 1",
               r"$\nu_i=\frac{1}{2}\left(\|\lambda_i\|+\frac{1}{\|\lambda_i\|}\right)$"),
            Eq("4", r"Time constant, a measure of how fast an error grows. The number of turns in which it grows by the factor $e$ is $1/|\mathrm{Re}(\ln\lambda_{\max})|$; "
               r"the paper also divides by the period, in the unit of time of the three-body problem",
               r"$\tau=\frac{1}{\left|\mathrm{Re}\left(\ln\lambda_{\max}\right)\right|}\,\frac{1}{P}$"),
            Eq("", "Period of an orbit with $p$ turns in $q$ synodic months", r"$P=\frac{q}{p}\,P_{syn}\,,\qquad P_{syn}\approx29.5\ \mathrm{days}$"),
        ),
        symbols=((r"$d,\ r$", "distances to the Earth and to the Moon"),) + _CR3BP_SYMBOLS[:2] + (
            (r"$\lambda_i$", r"eigenvalues of $\Phi(t+P,t)$, the state transition matrix over one period"),
            ("$P$", "period of the orbit"),
        ),
        steps=(
            "Start from a halo orbit close to the bifurcation from the Lyapunov orbits about L2. Correct it: it starts on the $xz$-plane at a right angle and must cross "
            "this plane at a right angle again after half a period.",
            "Follow the family towards the Moon in small steps.",
            "For each member compute the closest distance to the Moon, the period and the two indices of Eq. 3.",
            "Read off the largest index of the near-rectilinear part, and the index of the first member of the family.",
            "Find the members with the periods 2/9 and 1/4 of 29.5 days.",
        ),
        figure="Top: the two stability indices along the family, as in Fig. 2(b) of the paper; negative values belong to negative eigenvalues, and the paper draws their size. Bottom: "
               "the 9:2 and the 4:1 orbit in the $yz$-plane, which is at a right angle to the line from the Earth to the Moon.",
        further=("The orbits between closest distances of about 1,800 and 17,400 km are the near-rectilinear ones. How large is the index just outside?",
                 "Open the page, take the 9:2 orbit and press the button for the real ephemeris: how far does it stay from the ideal orbit?"),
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
        question="Which periodic orbits exist in the plane of the Earth and the Moon, how do they form families, and which of them are stable?",
        background=(
            "In the years before people first flew to the Moon, Broucke computed several thousand periodic orbits, sorted them into families and printed the initial values of many of them. "
            "The tables are still a good test: anyone can start from a printed line and see whether the orbit closes.",
            r"Close to L1 the motion can be solved with pencil and paper, because the equations become linear. There are solutions that grow or shrink as $e^{\pm\alpha t}$, and small "
            r"ellipses with the period $2\pi/\beta$. The family G starts from these ellipses; its orbits are the Lyapunov orbits about L1.",
            "The family C starts with small retrograde circles about the Moon. Larger members are known today as distant retrograde orbits; Artemis I flew one. Orbit 116, "
            "compared here, is far along the family: it is large enough to go round the Earth too, and it is unstable.",
        ),
        equations=(
            Eq("8", "Distances to the two bodies", r"$r_1^2=(x-x_1)^2+y^2\,,\qquad r_2^2=(x-x_2)^2+y^2$"),
            Eq("9", "Equations of motion",
               r"$\frac{d^2x}{dt^2}-2\frac{dy}{dt}-x=-\frac{\partial V}{\partial x}\,,\qquad \frac{d^2y}{dt^2}+2\frac{dx}{dt}-y=-\frac{\partial V}{\partial y}$"),
            Eq("5", "Potential of the two bodies", r"$V=-\frac{1-\mu}{r_1}-\frac{\mu}{r_2}$"),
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
            r"Compute L1 and the second derivatives of the potential there, and solve the characteristic equation: this gives $\alpha$, $\beta$, the period $2\pi/\beta$ and the shape of the small ellipses.",
            r"Take a line of a table: start $x_0$, speed $\dot{y}_0$, half period, and the number $N$ of crossings of the $x$-axis in half a turn. Integrate from $(x_0,0,0,\dot{y}_0)$ to the "
            "$N$-th crossing: the first for the two orbits of family G, the second for orbit 116.",
            r"Correct $\dot{y}_0$ until $\dot{x}$ is zero at this crossing. By symmetry the orbit then closes. The corrected speed should be the printed one.",
            "Integrate the state transition matrix over one period and compute $k$.",
        ),
        figure="The two orbits of family G about L1 and the orbit of family C that are compared in the table.",
        further=(r"Halo writes the stability index as $\nu=k/2$. Which values of $\nu$ are stable?",
                 "Open the page and look at the family about L1. Does the stability index rise or fall as the orbits grow?"),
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
