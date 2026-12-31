"""The Theory panel: what a page computes, the equations, a diagram, how to use it, sources.

One entry per page in THEORY. The part that follows the inputs of the page is a tex.LiveText that the page fills
(Page.live_text); the panel puts the two together. It opens from the bar above the page (Theory, F1). Python and MATLAB code is in code_export.py (Code, ⇧⌘C).
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtWidgets

from .tex import LiveText, MathView, section


@dataclass(frozen=True)
class Theory:
    what: str                               # one or two sentences
    equations: tuple[tuple[str, str], ...]  # (what it is, equation in LaTeX)
    steps: tuple[str, ...]                  # how to use the page
    read: tuple[str, ...] = ()              # how to read the result
    sources: tuple[str, ...] = ()
    diagram: str = ""                       # name of a function in diagrams.py


_CR3BP = (
    ("Equations of motion, rotating frame, distances in LU and time in TU",
     r"\begin{aligned}\ddot{x}-2\dot{y}&=\frac{\partial\Omega}{\partial x}\,,\quad\ddot{y}+2\dot{x}=\frac{\partial\Omega}{\partial y}\,,\quad\ddot{z}=\frac{\partial\Omega}{\partial z}\\\Omega&=\frac{x^2+y^2}{2}+\frac{1-\mu}{r_1}+\frac{\mu}{r_2}\,,\qquad\mu=\frac{m_2}{m_1+m_2}\end{aligned}"),
    ("Jacobi constant, conserved along every trajectory",
     r"C=2\Omega-(\dot{x}^2+\dot{y}^2+\dot{z}^2)"),
)

THEORY: dict[str, Theory] = {
    "SolarSystemAtlasPage": Theory(
        diagram="orbit",
        what="The bodies of the Solar System with their shape, orbit and physical data. Pick a body and open the design "
             "page that fits it, or the missions that went there.",
        equations=(
            ("Orbit about the central body ($e<1$ ellipse, $e>1$ hyperbola)",
             r"r=\frac{a(1-e^2)}{1+e\cos\nu}"),
            ("Speed at distance $r$",
             r"v^2=GM\left(\frac{2}{r}-\frac{1}{a}\right)"),
            ("Period of an ellipse; excess speed of a hyperbola",
             r"T=2\pi\sqrt{\frac{a^3}{GM}}\,,\qquad v_\infty=\sqrt{-\frac{GM}{a}}"),
            ("Surface gravity and escape speed",
             r"g=\frac{GM}{R^2}\,,\qquad v_{\mathrm{esc}}=\sqrt{\frac{2GM}{R}}"),
        ),
        steps=("Choose a body in the list, or type its name.",
               "Look at its shape, orbit and data; the button under the list opens the missions that went there.",
               "Press Design a mission to this body."),
        read=("Orbits are drawn from osculating elements: they are correct near the epoch of the elements and drift "
              "away from the real motion over the years.",),
        sources=("Curtis, Orbital Mechanics for Engineering Students, Ch. 2",
                 "JPL Horizons and Small-Body Database (elements and physical data)"),
    ),
    "MissionsPage": Theory(
        diagram="flyby",
        what="Trajectories of flown and planned missions, from the ephemerides of JPL and ESA. The positions are the "
             "published ones, joined by a cubic between them.",
        equations=(
            ("Speed relative to a planet far from it, before and after a flyby: the direction changes, the size does not",
             r"|\mathbf{v}_\infty^-|=|\mathbf{v}_\infty^+|=v_\infty"),
            ("Angle by which a flyby with periapsis $r_p$ turns it",
             r"\sin\frac{\delta}{2}=\frac{1}{1+r_p v_\infty^2/\mu}"),
            ("Change of the velocity about the Sun",
             r"\Delta v=2\,v_\infty\sin\frac{\delta}{2}"),
            (r"Turning frame used for missions at Lagrange points: $x$ points from the larger body to the smaller one, $z$ along the orbit normal, and $\mathbf{r}_{\mathrm{body}}$ is the body at the centre of the picture",
             r"\mathbf{r}'=[\hat{x}\ \hat{y}\ \hat{z}]^T(\mathbf{r}-\mathbf{r}_{\mathrm{body}})"),
        ),
        steps=("Choose a mission, or type a body such as Jupiter to list the missions that went there.",
               "Play the trajectory, or click a line of the table to jump to a flyby.",
               "Drag the spacecraft to turn it.",
               "The button under the list opens the page that designs such a mission."),
        read=("In the table, the altitude is the distance from the surface at the closest point and the speed is relative to the "
              r"body: $v^2=v_\infty^2+2\mu/r_p$.",
              "A flyby that passes behind a planet adds speed about the Sun, one that passes in front of it takes speed away."),
        sources=("JPL Horizons and the ESA SPICE Service; the source of each trajectory is written next to the page title",
                 "Curtis, Ch. 8 (flybys)", "NASA 3D Resources (most of the models)"),
    ),
    "OrbitBasicsPage": Theory(
        diagram="orbit",
        what="One orbit about one body: its shape, its ground track, how the oblateness of the body turns it, and "
             "when it is in shadow.",
        equations=(
            ("Two-body motion",
             r"\ddot{\mathbf{r}}=-\frac{\mu}{r^3}\,\mathbf{r}"),
            ("Energy and angular momentum, both conserved",
             r"\varepsilon=\frac{v^2}{2}-\frac{\mu}{r}=-\frac{\mu}{2a}\,,\qquad h=|\mathbf{r}\times\mathbf{v}|=\sqrt{\mu a(1-e^2)}"),
            ("Period",
             r"T=2\pi\sqrt{\frac{a^3}{\mu}}"),
            (r"Drift of the node and of the periapsis due to $J_2$, with $p=a(1-e^2)$ and $n=\sqrt{\mu/a^3}$",
             r"\begin{aligned}\dot{\Omega}&=-\frac{3}{2}J_2\,n\left(\frac{R}{p}\right)^2\cos i\\\dot{\omega}&=\frac{3}{4}J_2\,n\left(\frac{R}{p}\right)^2(5\cos^2 i-1)\end{aligned}"),
        ),
        steps=("Choose the central body and a preset, or type the elements.",
               "Change one element at a time and watch the 3D view and the ground track.",
               "Use Vary to see how the period, the node drift or the eclipse time depends on one element."),
        read=(r"$\dot{\Omega}=0.9856^\circ$/day keeps the orbit plane at a fixed angle to the Sun (Sun-synchronous).",
              r"$5\cos^2i=1$ ($i=63.43^\circ$) keeps the periapsis where it is (critical inclination)."),
        sources=("Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), Ch. 2, 4 and 12", "Walter, Astronautics, 3rd ed. (2018), Eq. 12.3.23, for the rates by $J_2$"),
    ),
    "TransferPage": Theory(
        diagram="lambert",
        what="Trajectories between planets, or to an asteroid or comet, with flybys and deep-space burns. The planets "
             "move as in JPL DE440; the spacecraft follows Kepler arcs about the Sun between them.",
        equations=(
            ("Lambert's problem: the arc between two positions in a given time",
             r"(\mathbf{r}_1,\ \mathbf{r}_2,\ \Delta t)\ \rightarrow\ (\mathbf{v}_1,\ \mathbf{v}_2)"),
            ("Launch energy and arrival speed",
             r"C_3=|\mathbf{v}_1-\mathbf{v}_{\mathrm{planet}}|^2\,,\qquad v_\infty=|\mathbf{v}_2-\mathbf{v}_{\mathrm{target}}|"),
            ("Burn from a circular parking orbit of radius $r$",
             r"\Delta v=\sqrt{v_\infty^2+\frac{2\mu}{r}}-\sqrt{\frac{\mu}{r}}"),
            ("Turn of an unpowered flyby with periapsis $r_p$",
             r"\sin\frac{\delta}{2}=\frac{1}{1+r_p v_\infty^2/\mu}"),
            (r"The B-plane: where to aim, with $\mathbf{B}$ from the planet to the incoming asymptote and $\hat{\mathbf{k}}$ the pole of the ecliptic",
             r"\hat{\mathbf{S}}=\frac{\mathbf{v}_\infty^-}{v_\infty}\,,\quad \hat{\mathbf{T}}=\frac{\hat{\mathbf{S}}\times\hat{\mathbf{k}}}{|\hat{\mathbf{S}}\times\hat{\mathbf{k}}|}\,,"
             r"\quad \hat{\mathbf{R}}=\hat{\mathbf{S}}\times\hat{\mathbf{T}}\,,\quad |\mathbf{B}|=r_p\sqrt{1+\frac{2\mu}{r_p v_\infty^2}}"),
        ),
        steps=("Set the target and the launch window.",
               "Find the flybys tries every order of the planets ticked, up to the number of flybys set, on a grid of dates and lists the cheapest routes; select one to use it.",
               "Press Design trajectory and select a solution in the table.",
               "Press Choose a rocket: the launch energy and the mass go to the Rockets page.",
               "The tab Gravity assist explains one flyby in eight steps: a real one, or one of your own from the tab Flybys."),
        read=("A lower $C_3$ lets the same rocket launch more mass.",
              "Halo repeats the search from different starts, and the title of the table says how many ended at the best solution. "
              "Agreement is a good sign and no proof. Search longer, next to it, looks for a cheaper one.",
              r"The arcs are patched conics. Refine in the ephemeris model before quoting a $\Delta v$ to the metre per second."),
        sources=("Curtis, Ch. 5 and 8", "Izzo, Revisiting Lambert's problem, Celest. Mech. Dyn. Astron. 121 (2015)",
                 "Addis, Cassioli, Locatelli and Schoen, Comput. Optim. Appl. 48 (2011) 635, for the search by basin hopping",
                 "Landau, Campagnola and Pellegrini, Star searches for patched-conic trajectories, J. Astronaut. Sci. 69 (2022) 1613"),
    ),
    "MoonToursPage": Theory(
        diagram="pump",
        what="Tours of the moons of a planet: repeated flybys of one moon change the size and the inclination of the "
             "orbit about the planet.",
        equations=(
            (r"Orbit after a flyby, from the speed relative to the moon and the pump angle $\alpha$",
             r"v^2=v_M^2+v_\infty^2+2\,v_M v_\infty\cos\alpha"),
            ("Tisserand parameter, unchanged by a flyby ($a$ in units of the moon's orbit)",
             r"T=\frac{1}{a}+2\sqrt{a(1-e^2)}\,\cos i=3-\frac{v_\infty^2}{v_M^2}"),
            ("Largest turn per flyby",
             r"\sin\frac{\delta}{2}=\frac{1}{1+r_p v_\infty^2/\mu_M}"),
            ("Resonance $p:q$, $p$ revolutions of the moon to $q$ of the spacecraft, so that the two meet again",
             r"p\,T_{\mathrm{moon}}=q\,T_{\mathrm{spacecraft}}"),
        ),
        steps=("Choose the planet, the moon and the speed relative to it.",
               "Compute the tour and step through the flybys.",
               "Use the Tisserand graph to see which moons and resonances can be reached at this speed."),
        read=(r"Each contour of the Tisserand graph is one $v_\infty$ at one moon: a flyby moves along the contour, "
              "and two contours that cross give a transfer between moons.",),
        sources=("Campagnola and Russell, Endgame Problem, Parts 1 and 2, J. Guid. Control Dyn. 33 (2010)",
                 "Strange and Longuski, Graphical Method for Gravity-Assist Trajectory Design, J. Spacecr. Rockets 39 (2002)"),
    ),
    "FramesPage": Theory(
        diagram="axes",
        what="Components of one vector in two sets of axes. A change of axes is built from turns about single axes, and "
             "every step is written in symbols and in numbers. Synodic frames, which turn with two bodies, are converted to inertial axes and to "
             "each other, for circular orbits or with the real bodies on a date.",
        equations=(
            ("Turn of the axes about the third axis by an angle $a$",
             r"R_3(a)=\begin{bmatrix}\cos a&\sin a&0\\-\sin a&\cos a&0\\0&0&1\end{bmatrix}"),
            ("Inertial to perifocal axes",
             r"C=R_3(\omega)\,R_1(i)\,R_3(\Omega)"),
            ("The inverse is the transpose",
             r"\mathbf{r}_{\mathrm{old}}=C^T\,\mathbf{r}_{\mathrm{new}}"),
            (r"Velocity when the new axes turn at $\omega$",
             r"\mathbf{v}_{\mathrm{new}}=C\,\mathbf{v}_{\mathrm{old}}-\omega\times\mathbf{r}_{\mathrm{new}}"),
            (r"Synodic axes of two bodies on a date, from the position $\mathbf{R}$ and velocity $\mathbf{V}$ of the second relative to the first",
             r"\hat{\mathbf{x}}=\frac{\mathbf{R}}{L}\,,\quad\hat{\mathbf{z}}=\frac{\mathbf{R}\times\mathbf{V}}{h}\,,\quad\hat{\mathbf{y}}=\hat{\mathbf{z}}\times\hat{\mathbf{x}}\,,"
             r"\quad L=|\mathbf{R}|\,,\quad h=|\mathbf{R}\times\mathbf{V}|"),
            (r"Their angular velocity, with the acceleration $\mathbf{A}$ of the second body",
             r"\omega=\left(\frac{L\,(\mathbf{A}\cdot\hat{\mathbf{z}})}{h},\ 0,\ \frac{h}{L^2}\right)"),
            (r"Units of the synodic frame, with $\mathbf{q}$ in km along the synodic axes",
             r"\xi=\frac{\mathbf{q}}{L}\,,\qquad\xi'=\frac{\dot{\mathbf{q}}-\dot{L}\,\xi}{\omega_z\,L}"),
        ),
        steps=("Choose a change of axes and move the angles.",
               "For synodic frames choose “Synodic frames, on a date”, the two frames and the date. Swap goes the other way.",
               "Press Turn the axes to see the rotations one after the other.",
               "Type your own vector, or paste a matrix in the second tab to get its angles."),
        read=("The order matters: the first rotation stands on the right of the product.",
              "Books differ in the convention. Here the axes turn and the vector stands still; a matrix that turns the vector is the transpose.",
              "In a synodic frame on a date the two bodies stand still although their distance changes, because the unit of length is the distance of the moment."),
        sources=("Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), Sec. 4.5 and 4.6, eqs. (4.32)–(4.49)",
                 "Dei Tos and Topputo, Trajectory refinement of three-body orbits in the real solar system model, Adv. Space Res. 59 (2017)",
                 "Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design, eqs. (5.3.15)–(5.3.21)",
                 "NAIF, SPICE Rotation Required Reading"),
    ),
    "CorrectionPage": Theory(
        diagram="shooting",
        what="How a rough guess becomes a periodic orbit of the three-body problem, and how one orbit becomes a family. Every step "
             "shows its matrices; The mathematics derives them.",
        equations=_CR3BP + (
            ("State transition matrix, integrated with the trajectory", r"\dot{\Phi}=A(t)\,\Phi\,,\qquad\Phi(0)=I"),
            ("Conditions half a period after a start at a right angle to the $xz$ plane", r"F(X)=(y,\ \dot{x},\ \dot{z})_{T/2}=0"),
            ("Newton's step", r"\Delta X=-DF^{-1}F"),
            (r"Continuation along the tangent $\hat{t}$ of the family", r"DF\,\hat{t}=0\,,\qquad(U-U_k)\cdot\hat{t}=\Delta s"),
            ("Multiple shooting: each arc ends where the next one starts, and the shortest step is taken ($DF^{+}$ is the pseudo-inverse)",
             r"\varphi_{T/n}(\mathbf{x}_i)-\mathbf{x}_{i+1}=0\,,\qquad\Delta X=-DF^{+}F"),
        ),
        steps=("Choose a system and a family, or type your own first guess.",
               "Move the slider through the iterations; change the guess and watch the steps change.",
               "Open the corrected orbit in Periodic orbits, or copy it.",
               "Multiple shooting starts from a worse guess and compares one arc with several. Change the number of arcs and the error."),
        read=(r"The error is about squared at each step near the solution: $10^{-2}$, $10^{-4}$, $10^{-8}$.",
              "Set $z_0=0$ for a planar orbit."),
        sources=("Howell, Celest. Mech. 32, 53–71 (1984)",
                 "Keller, in Applications of Bifurcation Theory, Academic Press (1977)",
                 "Stoer and Bulirsch, Introduction to Numerical Analysis, Sec. 7.3.5, for multiple shooting"),
    ),
    "CR3BPPage": Theory(
        diagram="cr3bp",
        what="Families of periodic orbits near the libration points and about the smaller body in the circular "
             "restricted three-body problem.",
        equations=_CR3BP + (
            ("Periodicity: an orbit that crosses the $xz$ plane at a right angle twice is closed",
             r"F(X)=(y,\ \dot{x},\ \dot{z})\ \mathrm{at}\ T/2\ =0"),
            (r"Differential correction with the state transition matrix $\Phi$",
             r"\Delta X=-DF^{+}F\,,\qquad\dot{\Phi}=A(t)\,\Phi"),
            (r"Pseudo-arclength continuation along the tangent $\hat{t}$ of the family",
             r"(X-X_k)\cdot\hat{t}=\Delta s"),
            (r"Stability index from the largest eigenvalue $\lambda_{\max}$ of the monodromy matrix $\Phi(T,0)$, as in JPL’s catalogue. It is 1 when all eigenvalues have size 1. Check every nontrivial multiplier, especially at repeated roots",
             r"\nu=\frac{1}{2}\left(|\lambda_{\max}|+\frac{1}{|\lambda_{\max}|}\right)"),
            (r"Quasi-periodic orbits: a curve $\mathbf{v}(\theta)$ that the flight over the time $T$ turns into itself",
             r"\varphi_T(\mathbf{v}(\theta))=\mathbf{v}(\theta+\rho)"),
        ),
        steps=("Choose the system, the point and the family, then Compute family.",
               "Move the member slider, or click a point in the Family tab, to pick one orbit.",
               "Compute its manifolds, keep it in Compare, or move it to the ephemeris model. Differential correction, under Learn, shows how "
               "such an orbit is found.",
               "In the tab Station-keeping, give the errors of the navigation and of the burns and press Compute the cost. Many flights with random errors are simulated.",
               "In the tab Tori, choose a size and press Find the torus: orbits that wind around the selected one without closing."),
        read=("Orbits that would pass through a body are left out unless Leave out orbits that hit a body is cleared, under More options.",
              "The cost of station-keeping is the mean of simulated flights in the circular three-body problem; sunlight pressure and the real orbits of the bodies add to it."),
        sources=("Szebehely, Theory of Orbits (1967)", "Howell, Celest. Mech. 32, 53–71 (1984)",
                 "Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design, Ch. 2, 4 and 6",
                 "Muralidharan, PhD thesis, Purdue University (2021), Ch. 5, and Parker and Anderson (2013), Sec. 6.6, for station-keeping",
                 "Gómez and Mondelo, Physica D 157, 283 (2001), and Olikara and Scheeres, Adv. Astronaut. Sci. 145, 911 (2012), for tori; more sources in the theory of the tab Tori"),
    ),
    "OrbitTransferPage": Theory(
        diagram="transfer",
        what="Transfers with impulses from a circular parking orbit to a halo, Lyapunov, distant retrograde or near-rectilinear orbit of the three-body problem. They are found "
             "backwards in time, from the orbit to the parking orbit.",
        equations=_CR3BP + (
            (r"Path that joins the orbit without a burn: a point at $\varepsilon$ from it along the stable direction $\mathbf{v}_s$ of the monodromy matrix",
             r"\mathbf{x}=\mathbf{x}(\tau)\pm\varepsilon\,\mathbf{v}_s(\tau)\,,\qquad\Phi(T,0)\,\mathbf{v}_s=\lambda_s\,\mathbf{v}_s\,,\quad|\lambda_s|<1"),
            (r"Condition for the arrival burn $\Delta\mathbf{v}_2$, made at the point $\mathbf{x}_m$ of this path: going back from it, the periapsis is on the parking orbit",
             r"r_p(\mathbf{x}_m,\Delta\mathbf{v}_2)=R+h"),
            (r"Departure along the velocity, from the circular orbit of radius $r_p$; $v_p$ is the speed there in axes that do not turn",
             r"\Delta v_1=v_p-\sqrt{\frac{GM}{r_p}}"),
            ("What is made as small as possible, within the longest flight time",
             r"\min\ |\Delta\mathbf{v}_1|+|\Delta\mathbf{v}_2|\qquad t\leq t_{\max}"),
        ),
        steps=("Choose the system and the orbit to reach, or take the orbit of the page Periodic orbits.",
               "Choose the route, the altitude of the parking orbit and the longest flight, then Find transfers.",
               "Click a transfer in the plot of cost against flight time, or in the table."),
        read=("Every transfer in the table is cheaper than all the faster ones.",
              "The results are local minima, in a model without a date: the Sun's pull and the eccentric orbit of the Moon are left out.",
              "The manifold of a small orbit about L1 or L2 of the Earth–Moon system stays far from the Earth. Then a burn is needed to reach it."),
        sources=("Parker and Anderson, Low-Energy Lunar Trajectory Design, JPL Deep Space Communications and Navigation Series (2013), Sec. 3.3",
                 "Howell, Barden and Lo, J. Astronaut. Sci. 45(2), 161–178 (1997)",
                 "Ueda, IAC-26-C1.7.1 (2026), for transfers to the Gateway orbit with a burn near the Moon"),
    ),
    "ManifoldStepsPage": Theory(
        diagram="manifold",
        what="How the stable or unstable manifold of a periodic orbit is computed: the monodromy matrix, its eigenvectors, a small step off the orbit, and the section that the "
             "tube crosses. Every step shows its numbers.",
        equations=_CR3BP + (
            ("State transition matrix, integrated with the orbit; after one period it is the monodromy matrix",
             r"\dot{\Phi}=A(t)\,\Phi\,,\qquad\Phi(0)=I\,,\qquad M=\Phi(T,0)"),
            (r"Its eigenvalues come in pairs, because the product of a pair is 1",
             r"M\,\mathbf{v}=\lambda\,\mathbf{v}\,,\qquad\left(\lambda,\ \frac{1}{\lambda}\right),\ (1,\ 1),\ \left(\lambda_3,\ \frac{1}{\lambda_3}\right)"),
            ("The direction at another point of the orbit",
             r"\mathbf{v}(\tau)=\Phi(\tau,0)\,\mathbf{v}(0)"),
            (r"Start of the path from this point, $\varepsilon$ away in position",
             r"\mathbf{x}(\tau)\pm\varepsilon\,\frac{\mathbf{v}(\tau)}{|\mathbf{v}_r(\tau)|}"),
        ),
        steps=("Choose an orbit, the stable or the unstable manifold, and the side.",
               "Go through the seven steps with the buttons or with Play; the picture and the plot follow.",
               "Look for connections opens the page that joins two manifolds."),
        read=(r"A small $\varepsilon$ follows the true manifold better, but the path needs longer to leave: the time grows with $\ln(1/\varepsilon)$.",
              "All paths of a tube have nearly the Jacobi constant of the orbit, so on a section of a planar problem the tube is a closed curve in two coordinates."),
        sources=("Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design (2011), Ch. 3 and 4",
                 "Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), Sec. 2.6.10"),
    ),
    "IntegratorsPage": Theory(
        diagram="leapfrog",
        what="One orbit computed by nine integrators: eight with the same number of force evaluations, and DOP853 with a tolerance. The error of the energy and of the position shows which one to trust, and for how long.",
        equations=(
            ("The energy of a light body near two heavy ones, with the larger one at the origin and axes that turn at the rate 1",
             r"H=\frac{\mathbf{p}^2}{2}-(x\,p_y-y\,p_x)-\frac{1-\mu}{|\mathbf{q}|}-\frac{\mu}{|\mathbf{q}-\hat{\mathbf{x}}|}+\mu\,x\,,\qquad \mathbf{p}=\dot{\mathbf{q}}+\hat{\mathbf{z}}\times\mathbf{q}"),
            (r"Leapfrog: half a drift $D$, a kick $K$, half a drift, each of them an exact motion",
             r"\Psi_h=D_{h/2}\,K_h\,D_{h/2}"),
            ("A method of higher order from leapfrog steps (Yoshida)",
             r"\Psi_{w_1h}\,\Psi_{w_0h}\,\Psi_{w_1h}\,,\qquad w_1=\frac{1}{2-2^{1/3}}\,,\quad w_0=1-2w_1"),
            (r"The test of a symplectic step, with $M$ the derivative of the new state by the old one",
             r"M^{\mathsf{T}}J\,M=J\,,\qquad J=\begin{bmatrix}0&I\\-I&0\end{bmatrix}"),
        ),
        steps=("Choose an orbit and the number of revolutions.",
               "Set the number of force evaluations per revolution: it is the same for the eight methods with a fixed step. DOP853 follows its tolerance.",
               "Compare the methods in the views Errors, Path and Cost."),
        read=("The energy error of a symplectic method with a small enough fixed step stays within a band; that of the others grows.",
              "A small energy error does not prove a small position error: the body may be on the right orbit at the wrong place.",
              "On an unstable orbit every method loses the position after a few revolutions."),
        sources=("Hairer, Lubich and Wanner, Geometric Numerical Integration (2006), Ch. II, VI and IX", "Yoshida, Phys. Lett. A 150 (1990)", "Wisdom and Holman, Astron. J. 102 (1991)"),
    ),
    "PoincarePage": Theory(
        diagram="islands",
        what="Many orbits with the same Jacobi constant, each drawn as the points where it passes a section. Ordered orbits give closed curves, chaotic ones fill areas. "
             "The resonant orbits, where the spacecraft and the smaller body make whole numbers of revolutions in the same time, sit in the centres of the islands and at the corners between them.",
        equations=_CR3BP + (
            (r"The section at the closest points to the larger body, with $\mathbf{r}$ measured from it, and the two numbers drawn",
             r"\mathbf{r}\cdot\dot{\mathbf{r}}=0\,,\ \ \frac{\mathrm{d}}{\mathrm{d}t}(\mathbf{r}\cdot\dot{\mathbf{r}})>0\,;\qquad\theta=\arctan\frac{y}{x+\mu}\,,\quad\frac{1}{a}=\frac{2}{r}-\frac{|\dot{\mathbf{r}}+\hat{\mathbf{z}}\times\mathbf{r}|^2}{1-\mu}"),
            ("Semi-major axis of the $p:q$ resonance, from Kepler's third law",
             r"a_{p:q}=\left[(1-\mu)\,\frac{q^2}{p^2}\right]^{1/3}"),
            (r"The return map $M$ of small deviations after one period keeps areas, so the eigenvalues follow from its trace",
             r"\det M=1\,,\qquad\nu=\frac{\mathrm{tr}\,M}{2}\,,\qquad\lambda=\nu\pm\sqrt{\nu^2-1}"),
            (r"The motion seen in a mirror, with the time reversed, is also a motion: the stable manifold is the mirror image of the unstable one",
             r"(x,\,y,\,\dot{x},\,\dot{y},\,t)\rightarrow(x,\,-y,\,-\dot{x},\,\dot{y},\,-t)"),
        ),
        steps=("Choose the system and the Jacobi constant. The text below it says whether the way past the smaller body is open.",
               "Click a point of the map to fly the orbit that starts there.",
               "Choose a resonance: circles mark its stable orbit, crosses the unstable one, and the curves are the manifolds of the unstable one.",
               "Zoom in and press Fill the part on the screen to see smaller islands."),
        read=("An orbit cannot cross a closed curve of the map: inside an island it stays there for ever.",
              "Where the stable and the unstable manifold cross, orbits leave the resonance and return to it. If the manifolds of two resonances reach each other, a spacecraft can go from one to the other without fuel.",
              "Whether an orbit is ordered is decided from a finite number of points. Near the edge of an island more points can change the answer.",
              "The motion here is in the plane of the two bodies."),
        sources=("Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design (2011), Ch. 2 and 3",
                 "Hénon, Numerical exploration of the restricted problem VI, Astron. Astrophys. 9 (1970) 24, for maps of this kind",
                 "Ross and Scheeres, SIAM J. Appl. Dyn. Syst. 6 (2007) 576, for the map at the closest points",
                 "JPL Three-Body Periodic Orbit Catalog, for the comparison of the resonant orbits"),
    ),
    "BurnSearchPage": Theory(
        diagram="valleys",
        what="A small trajectory optimisation that can be followed by eye: one burn raises an orbit, and the time and the direction of the burn are chosen so that it costs least.",
        equations=(
            ("Speed needed after the burn, for the semi-major axis $a_2$",
             r"v_2^2=GM\left(\frac{2}{r}-\frac{1}{a_2}\right)"),
            (r"Size of the burn along the unit vector $\mathbf{u}$",
             r"\Delta v=-\mathbf{v}_1\cdot\mathbf{u}\pm\sqrt{(\mathbf{v}_1\cdot\mathbf{u})^2+v_2^2-v_1^2}"),
            ("Steepest descent and Newton's method",
             r"\mathbf{x}_{k+1}=\mathbf{x}_k-s\,\frac{\nabla J}{|\nabla J|}\,,\qquad\mathbf{x}_{k+1}=\mathbf{x}_k-(\nabla^2J)^{-1}\,\nabla J"),
        ),
        steps=("Drag the spacecraft along its orbit, or click in the picture of the cost, to choose a first guess.",
               "Press Optimise, or One step.",
               "Start on the other side of the orbit and see where the search ends.",
               "Let the direction free, or take a more eccentric orbit, and compare."),
        read=("A method that follows the slope usually ends in the valley where it starts. A population looks into all of them but needs more evaluations.",
              "Real trajectories have many more unknowns and valleys. The searches on the page Interplanetary work on the same principle."),
        sources=("GODOT tutorials, Burn epoch and delta-v trade, European Space Agency (ESOC): the task and the numbers of the first orbit",
                 "Nocedal and Wright, Numerical Optimization (2006), Ch. 2 and 3",
                 "Storn and Price, J. Global Optimization 11 (1997) 341, for differential evolution",
                 "Curtis, Orbital Mechanics for Engineering Students, Ch. 6"),
    ),
    "OwnTrajectoryPage": Theory(
        diagram="intervals",
        what="A trajectory from a file, a table or a CCSDS Orbit Ephemeris Message, shown in any frame. Halo looks for the model that it obeys and for the velocity changes in it.",
        equations=(
            (r"A state of the file flown with a model to the time of a later one leaves $\delta\mathbf{r}$; compared with the bending of the path this is",
             r"q=\frac{|\delta\mathbf{r}|}{|\mathbf{r}_{k+1}-\mathbf{r}_k-\mathbf{v}_k\,(t_{k+1}-t_k)|}"),
            (r"A burn between two states: the path forwards from the first and backwards from the second meet at $t_b$",
             r"\mathbf{r}^{\rightarrow}(t_b)=\mathbf{r}^{\leftarrow}(t_b)\,,\qquad\Delta\mathbf{v}=\mathbf{v}^{\leftarrow}(t_b)-\mathbf{v}^{\rightarrow}(t_b)"),
            ("Ephemeris model, bodies from JPL DE440",
             r"\ddot{\mathbf{r}}=-\frac{GM}{r^3}\,\mathbf{r}+\sum_jGM_j\left(\frac{\mathbf{r}_j-\mathbf{r}}{|\mathbf{r}_j-\mathbf{r}|^3}-\frac{\mathbf{r}_j}{r_j^3}\right)"),
        ),
        steps=("Open a file with the button, from the menu, or by dropping it on the window. OEM files say what they contain.",
               "For a table, check the frame, the time and the unit of length on the left. Halo proposes them from the header and the size of the numbers.",
               "Under Show, choose the frame, and a model to draw together with the file.",
               "Save the states in the frame shown as CSV or OEM."),
        read=(r"$q$ is close to 0 for the right model and about 1 or more when the units, the scale of the time or the central body are wrong. Wrong axes or a wrong date show only as far as other bodies and the oblateness bend the path: from about $10^{-5}$ on a geostationary orbit to nearly 1 close to the Moon.",
              "A velocity change is found where the jump of the velocity stands out from its middle value in the file and is larger than 0.02 m/s. Rounded files hide small burns."),
        sources=("CCSDS 502.0-B, Orbit Data Messages, for the OEM format",
                 "Dei Tos and Topputo, Adv. Space Res. 59 (2017) 2117, for the synodic frames on a date"),
    ),
    "ConnectionsPage": Theory(
        diagram="section",
        what="Trajectories that leave one periodic orbit and arrive at another, or return to the same one, along the "
             "invariant manifolds, for no fuel or little.",
        equations=_CR3BP + (
            ("Unstable and stable directions of the periodic orbit",
             r"\Phi(T,0)\,v_u=\lambda\,v_u\,,\qquad\Phi(T,0)\,v_s=\lambda^{-1}v_s"),
            ("Start of a manifold arc from the point $x_0$ of the orbit",
             r"x=x_0\pm\varepsilon\,v"),
            (r"Connection on the section ($x=1-\mu$ around the smaller body; $y=0$, $x<-\mu$ around the larger body and outside both): the same position on both tubes",
             r"\Delta v=|\mathbf{v}_u-\mathbf{v}_s|"),
        ),
        steps=("Choose the two orbits and Find connections.",
               "Click a crossing on the section to draw its trajectory.",
               "Raise the number of cuts to find connections that go round the smaller body more often."),
        read=(r"Two planar orbits at the same Jacobi constant can be joined with $\Delta v=0$: the curves on the section have "
              "two dimensions to meet in. Three-dimensional orbits in general need a small burn.",),
        sources=("Koon, Lo, Marsden and Ross, Chaos 10, 427–469 (2000)",
                 "Gómez et al., Nonlinearity 17, 1571–1606 (2004)"),
    ),
    "CyclersPage": Theory(
        diagram="cr3bp",
        what=r"For the $(k_1,k_2)$ cyclers, count downward crossings beyond the primary and upward crossings beyond the secondary over one period.",
        equations=_CR3BP + (
            (r"Symmetric search: the start $(x_0,0,0,\dot{y}_0)$ has the given $C$, and at a later crossing of $y=0$",
             r"\dot{x}=0"),
            ("<b>The two stability indices.</b> For an orbit in the plane of the two bodies, a small push within the plane and one out of it do "
             "not influence each other. Each has its own index.<diagram>stability</diagram>"
             "The monodromy matrix $M$ turns a small push at the start into the error after one period. For a planar orbit it splits into two parts",
             r"\begin{aligned}\begin{pmatrix}\delta x\\\delta y\\\delta\dot{x}\\\delta\dot{y}\end{pmatrix}_{T}&=M_{\mathrm{plane}}\begin{pmatrix}\delta x\\\delta y\\\delta\dot{x}\\\delta\dot{y}\end{pmatrix}_{0}\\\begin{pmatrix}\delta z\\\delta\dot{z}\end{pmatrix}_{T}&=M_{z}\begin{pmatrix}\delta z\\\delta\dot{z}\end{pmatrix}_{0}\end{aligned}"),
            (r"The eigenvalues come in pairs $\lambda,1/\lambda$. Two of the four in the plane are always 1 (one for a step along the orbit, one because the Jacobi constant is conserved), so one "
             r"pair is left in each part",
             r"\nu=\frac{1}{2}\left(\lambda+\frac{1}{\lambda}\right)\,,\quad\nu_{\mathrm{plane}}=\frac{\mathrm{tr}\,M_{\mathrm{plane}}-2}{2}\,,\quad\nu_{\mathrm{vertical}}=\frac{\mathrm{tr}\,M_z}{2}"),
            (r"For a real index, $|\nu|<1$ gives a conjugate pair of unit-modulus multipliers. At $|\nu|=1$ the pair is repeated and needs further analysis. "
             r"If $|\nu|>1$, perturbations along the expanding eigenvector grow by the factor below per period.",
             r"\nu=\cos\alpha\quad(|\nu|<1)\,,\qquad |\lambda_{\max}|=|\nu|+\sqrt{\nu^2-1}\quad(|\nu|>1)"),
        ),
        steps=("Choose the system and the largest $k_1$ and $k_2$, then search.",
               "Click an orbit in the table to fly it.",
               "In the animation, Manifold flow shows what leaves and approaches an unstable orbit.",
               "The tab Real ephemeris corrects it among the real bodies, for ten start dates in one turn of the smaller body. The Theory panel "
               "explains how when that tab is open.",
               "Continue its family to see where it is stable and how close it comes to the smaller body."),
        read=("Close passes make an orbit sensitive: check the lowest altitude before calling a cycler useful.",
              "A continuous path in the real ephemeris for a few periods does not show that the motion is stable for longer.",),
        sources=("Ross and Roberts-Tsoukkas, AAS 25-621 (2025)", "Broucke, JPL TR 32-1168 (1968)"),
    ),
    "ModelFidelityPage": Theory(
        diagram="cr3bp",
        what="The same start state carried in models of increasing detail, to see when the simple model stops being "
             "good enough.",
        equations=(
            (r"Elliptic problem, pulsating frame, true anomaly $f$ as time, with $\Omega$ as in the circular problem",
             r"\begin{aligned}x''-2y'&=\frac{\Omega_x}{1+e\cos f}\\y''+2x'&=\frac{\Omega_y}{1+e\cos f}\\z''&=\frac{\Omega_z-z\,e\cos f}{1+e\cos f}\end{aligned}"),
            ("Bicircular problem: the CR3BP with a fourth body of mass $m_s$ on a circle of radius $a_s$ about the centre of mass of the two, in units of their mass and distance. It is the Sun for a planet and its moon, Jupiter for the Sun and a planet, Saturn for the Sun and Jupiter",
             r"\mathbf{a}_4=-m_s\frac{\mathbf{r}-\mathbf{r}_s}{|\mathbf{r}-\mathbf{r}_s|^3}-\frac{m_s}{a_s^3}\,\mathbf{r}_s"),
            ("Ephemeris model, bodies from JPL DE440",
             r"\ddot{\mathbf{r}}=-\frac{\mu}{r^3}\,\mathbf{r}+\sum_k\mu_k\left(\frac{\mathbf{r}_k-\mathbf{r}}{|\mathbf{r}_k-\mathbf{r}|^3}-\frac{\mathbf{r}_k}{r_k^3}\right)"),
        ),
        steps=("Choose the orbit, the epoch and the duration.",
               "Compare the models and look at the distance between them.",
               "Under More options, Corrected in each model joins the arcs again in every model, with no burn. The distance from the CR3BP path shows how far the path has to move."),
        read=(r"An unstable orbit multiplies any small difference between models by $\lambda$ every period, so a large distance "
              "at the end says more about the orbit than about the model.",),
        sources=("Szebehely, Theory of Orbits, Ch. 10 (elliptic problem)",
                 "Simó, Gómez, Jorba and Masdemont, The Bicircular Model near the Triangular Libration Points (1995)"),
    ),
    "LaunchVehiclePage": Theory(
        diagram="azimuth",
        what="How much each rocket can launch to the energy a trajectory needs, and which ones can carry the "
             "spacecraft.",
        equations=(
            ("Launch energy",
             r"C_3=v_\infty^2=v^2-\frac{2\mu}{r}"),
            ("Rocket equation, one stage",
             r"\Delta v=g_0\,I_{sp}\,\ln\frac{m_0}{m_f}"),
            ("Margin",
             r"\frac{\mathrm{capacity\ at\ }C_3-\mathrm{spacecraft\ mass}}{\mathrm{spacecraft\ mass}}"),
            (r"Launch azimuth $\beta$ for inclination $i$ from latitude $\varphi$, before the rotation of the Earth",
             r"\sin\beta=\frac{\cos i}{\cos\varphi}"),
        ),
        steps=("Set the destination, or bring $C_3$ and the mass from a designed trajectory.",
               "Read the ranked table: rockets that can do it come first.",
               "Click a rocket to see its capacity curve, fairing and source."),
        read=("Capacities between published points are interpolated. They are public figures for early studies, not an "
              "offer from the provider.",),
        sources=("Payload user's guides and provider pages, listed with each rocket",
                 "Curtis, Ch. 11 and 6"),
    ),
}


def theory_html(cls_name: str, live: str = "", lesson: bool = False, diagram: str | None = None) -> str:
    """Text of the panel for tex.MathView: formulas between dollar signs. `live` is the part with the numbers of the page;
    in a lesson it comes first and the general part is folded."""
    t = THEORY.get(cls_name)
    if t is None:
        return live
    diagram = t.diagram if diagram is None else diagram
    picture = f"<diagram>{diagram}</diagram>" if diagram else ""
    general = "".join(f"<p style='margin:5px 0 0 0;'>{name}</p>$${eq}$$" for name, eq in t.equations)
    if lesson:
        out = [picture, live, section("Equations of this page", True), f"<p>{t.what}</p>", general]
    else:
        out = [f"<p>{t.what}</p>", picture, section("Equations"), general]
        if live:
            out += [section("With your numbers"), live]
    if cls_name == "CorrectionPage":
        from .correction_page import mathematics_html
        out.append(mathematics_html())
    if t.read:
        out.append(section("Reading the result", lesson))
        out += [f"<p style='margin:2px 0;'>{s}</p>" for s in t.read]
    out.append(section("How to use this page", True))
    out.append("<ol style='margin:2px 0 6px 18px;'>" + "".join(f"<li>{s}</li>" for s in t.steps) + "</ol>")
    if t.sources:
        out.append(section("Sources of the equations", True))
        out += [f"<p style='margin:2px 0;'>{s}</p>" for s in t.sources]
    return "".join(out)


class TheoryDrawer(QtWidgets.QFrame):
    """Panel on the right of a page. It follows the tab in front and the inputs of the page."""
    closed = QtCore.Signal()

    def __init__(self, win, cls_name, title, page=None, parent=None):
        super().__init__(parent)
        self.setObjectName("theory_drawer")
        self.setMinimumWidth(320)
        self.cls_name, self.page = cls_name, page
        self.asked: bool | None = None                       # opened or closed by the user; None: it opens where a lesson is
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(12, 8, 8, 8)
        top = QtWidgets.QHBoxLayout()
        lab = QtWidgets.QLabel("Theory")
        lab.setObjectName("section")
        top.addWidget(lab, 1)
        self.all = QtWidgets.QPushButton("Expand all")
        self.all.setToolTip("Open or close every section of the derivation")
        self.all.clicked.connect(self._all)
        top.addWidget(self.all)
        b = QtWidgets.QPushButton("Close")
        b.clicked.connect(lambda: (self.hide(), self.closed.emit()))
        top.addWidget(b)
        v.addLayout(top)
        self.view = MathView(margin=4)
        self.view.folds.connect(self._name)
        v.addWidget(self.view, 1)
        self._soon = QtCore.QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.setInterval(40)
        self._soon.timeout.connect(self.refresh)
        for _w, live in getattr(page, "live", ()):
            live.changed.connect(self.later)
        self._from: LiveText | None = None

    def _all(self):
        self.view.unfold(self.view.folded())

    def _name(self):
        self.all.setText("Expand all" if self.view.folded() else "Fold all")

    def later(self, *_):
        if self.isVisible():
            self._soon.start()

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()

    def refresh(self):
        live = self.page.current_live() if self.page is not None else None
        top = live is not self._from
        self._from = live
        self.view.set_math(theory_html(self.cls_name, live.source() if live else "", bool(live and live.first), live.diagram if live else None))
        self._name()
        if top:
            self.view.verticalScrollBar().setValue(0)
