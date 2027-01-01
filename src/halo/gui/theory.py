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


_CURTIS = "Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014)"
_KOON = "Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design"
_PARKER = "Parker and Anderson, Low-Energy Lunar Trajectory Design, JPL Deep Space Communications and Navigation Series (2013)"
_PAVLAK = "Pavlak, Trajectory design and orbit maintenance strategies in multi-body dynamical regimes, PhD thesis, Purdue University (2013)"

_CR3BP = (
    (r"Equations of motion of the circular restricted three-body problem (CR3BP) in the rotating frame (Parker and Anderson, eqs. 2.1 to 2.7; Koon et al., eq. 2.3.8). The origin is the barycentre of the primaries, "
     r"the larger primary is at $x=-\mu$ and the smaller one at $x=1-\mu$, and $r_1$ and $r_2$ are the distances from them. The unit of length (LU) is the distance between the primaries and the unit of time (TU) is the "
     "inverse of their mean motion",
     r"\begin{aligned}\ddot{x}-2\dot{y}&=\frac{\partial\Omega}{\partial x}\,,\quad\ddot{y}+2\dot{x}=\frac{\partial\Omega}{\partial y}\,,\quad\ddot{z}=\frac{\partial\Omega}{\partial z}\\\Omega&=\frac{x^2+y^2}{2}+\frac{1-\mu}{r_1}+\frac{\mu}{r_2}\,,\qquad\mu=\frac{m_2}{m_1+m_2}\end{aligned}"),
    (r"Jacobi constant, which is conserved along every solution (Parker and Anderson, eq. 2.6). The integral in Koon et al., eq. 2.3.14, contains the additional constant $\mu(1-\mu)$",
     r"C=2\Omega-(\dot{x}^2+\dot{y}^2+\dot{z}^2)"),
)

THEORY: dict[str, Theory] = {
    "SolarSystemAtlasPage": Theory(
        diagram="orbit",
        what="This page lists the bodies of the Solar System with their shape, their osculating orbital elements and their physical parameters. For a selected body, the design page that corresponds "
             "to its orbit and the missions that have visited it can be opened.",
        equations=(
            (r"Distance on a Keplerian orbit with the semi-major axis $a$, the eccentricity $e$ and the true anomaly $\nu$ (Curtis, eq. 2.72). The orbit is an ellipse for $e<1$ and a hyperbola, with $a<0$, for $e>1$",
             r"r=\frac{a(1-e^2)}{1+e\cos\nu}"),
            ("Speed at the distance $r$ from a central body with the gravitational parameter $GM$ (Curtis, eqs. 2.81 and 2.110)",
             r"v^2=GM\left(\frac{2}{r}-\frac{1}{a}\right)"),
            ("Period of an elliptic orbit (Curtis, eq. 2.83) and hyperbolic excess speed (Curtis, eq. 2.112, where the semi-major axis of a hyperbola is counted positive)",
             r"T=2\pi\sqrt{\frac{a^3}{GM}}\,,\qquad v_\infty=\sqrt{-\frac{GM}{a}}"),
            ("Gravitational acceleration (Curtis, eq. 1.34) and escape speed (Curtis, eq. 2.91) at the surface of a spherical body of radius $R$",
             r"g=\frac{GM}{R^2}\,,\qquad v_{\mathrm{esc}}=\sqrt{\frac{2GM}{R}}"),
        ),
        steps=("Choose a body in the list, or enter its name.",
               "Examine its shape, orbit and data; the button under the list opens the missions that have visited the body.",
               "Press Design a mission to this body to open the corresponding design page."),
        read=("The orbits are drawn from osculating elements. They are therefore accurate only near the epoch of the elements, and the difference from the perturbed motion increases over the years.",),
        sources=(f"{_CURTIS}, eqs. (1.34), (2.72), (2.81), (2.83), (2.91), (2.110) and (2.112)",
                 "JPL Horizons and Small-Body Database, for the orbital elements and the physical parameters"),
    ),
    "MissionsPage": Theory(
        diagram="flyby",
        what="This page displays the trajectories of past and planned missions. The states are those of the ephemerides published by JPL and ESA, and cubic Hermite interpolation is applied "
             "between them.",
        equations=(
            ("Hyperbolic excess velocity relative to the planet before and after an unpowered flyby: in the two-body approximation the direction changes and the magnitude is conserved (Curtis, Section 8.9)",
             r"|\mathbf{v}_\infty^-|=|\mathbf{v}_\infty^+|=v_\infty"),
            (r"Turn angle of a flyby with the periapsis radius $r_p$ about a planet with the gravitational parameter $\mu$ (Curtis, eqs. 2.100 and 8.38)",
             r"\sin\frac{\delta}{2}=\frac{1}{1+r_p v_\infty^2/\mu}"),
            ("Magnitude of the change of the heliocentric velocity, which in the patched-conic approximation equals the change of the hyperbolic excess velocity (Curtis, eq. 8.74; Walter, Fig. 9.16)",
             r"\Delta v=2\,v_\infty\sin\frac{\delta}{2}"),
            (r"Rotating frame for missions at the libration points (Dei Tos and Topputo, eqs. 1 to 3, here without the scaling of the lengths): $\hat{x}$ is directed from the larger to the smaller primary, $\hat{z}$ is normal "
             r"to their orbit, $\hat{y}$ completes the right-handed frame, and $\mathbf{r}_{\mathrm{body}}$ is the position of the body at the centre of the plot",
             r"\mathbf{r}'=[\hat{x}\ \hat{y}\ \hat{z}]^T(\mathbf{r}-\mathbf{r}_{\mathrm{body}})"),
        ),
        steps=("Choose a mission, or enter a body such as Jupiter to list the missions that have visited it.",
               "Play the trajectory, or select a row of the table to display the corresponding flyby.",
               "Drag the spacecraft model to rotate it.",
               "Press the button under the list to open the page on which a mission of this type is designed."),
        read=("The table contains the altitude of the closest approach and the speed relative to the body at this point. In the two-body approximation this speed satisfies "
              r"$v^2=v_\infty^2+2\mu/r_p$ (Curtis, eq. 2.113).",
              "A flyby on the trailing side of a planet increases the heliocentric speed, and a flyby on the leading side decreases it (Curtis, Section 8.9)."),
        sources=("JPL Horizons and the ESA SPICE Service; the source of each trajectory is given next to the page title",
                 f"{_CURTIS}, eqs. (2.100), (2.113), (8.38) and (8.74), and Section 8.9, for flybys",
                 "Walter, Astronautics, 3rd ed. (2018), Fig. 9.16",
                 "Dei Tos and Topputo, Trajectory refinement of three-body orbits in the real solar system model, Adv. Space Res. 59 (2017) 2117, eqs. (1)–(3)",
                 "NASA 3D Resources, for most of the spacecraft models"),
    ),
    "OrbitBasicsPage": Theory(
        diagram="orbit",
        what="A Keplerian orbit about a single body is considered. Its shape, its ground track, the secular precession caused by the oblateness of the body and its eclipses are computed from the "
             "orbital elements.",
        equations=(
            (r"Equation of relative motion of the two-body problem, with the gravitational parameter $\mu$ of the central body (Curtis, eq. 2.22)",
             r"\ddot{\mathbf{r}}=-\frac{\mu}{r^3}\,\mathbf{r}"),
            ("Specific orbital energy (Curtis, eqs. 2.57 and 2.80) and specific angular momentum (Curtis, eq. 2.71). Both are conserved",
             r"\varepsilon=\frac{v^2}{2}-\frac{\mu}{r}=-\frac{\mu}{2a}\,,\qquad h=|\mathbf{r}\times\mathbf{v}|=\sqrt{\mu a(1-e^2)}"),
            ("Orbital period (Curtis, eq. 2.83)",
             r"T=2\pi\sqrt{\frac{a^3}{\mu}}"),
            (r"Secular rates of the right ascension of the ascending node and of the argument of periapsis due to the zonal harmonic $J_2$ (Walter, eq. 12.3.23), with the equatorial radius $R$, the semi-latus rectum "
             r"$p=a(1-e^2)$ and the mean motion $n=\sqrt{\mu/a^3}$",
             r"\begin{aligned}\dot{\Omega}&=-\frac{3}{2}J_2\,n\left(\frac{R}{p}\right)^2\cos i\\\dot{\omega}&=\frac{3}{4}J_2\,n\left(\frac{R}{p}\right)^2(5\cos^2 i-1)\end{aligned}"),
        ),
        steps=("Choose the central body and a preset, or enter the orbital elements.",
               "Change one element at a time and observe its effect on the 3D view and on the ground track.",
               "Use Vary to compute the period, the nodal precession or the eclipse duration as a function of one element."),
        read=(r"For $\dot{\Omega}=0.9856^\circ$/day the orbital plane maintains a constant mean angle to the direction of the Sun (Sun-synchronous orbit; Curtis, Section 4.7).",
              r"For $5\cos^2i=1$, that is $i=63.43^\circ$, the secular rate of the argument of periapsis vanishes (critical inclination)."),
        sources=(f"{_CURTIS}, eqs. (2.22), (2.57), (2.71), (2.80) and (2.83), and Chapters 4 and 12",
                 "Walter, Astronautics, 3rd ed. (2018), eq. (12.3.23), for the secular rates due to $J_2$"),
    ),
    "TransferPage": Theory(
        diagram="lambert",
        what="Trajectories to planets, asteroids and comets, with gravity assists and deep-space manoeuvres, are computed in the patched-conic approximation. The positions of the planets are taken "
             "from the ephemeris DE440, and the spacecraft follows heliocentric Keplerian arcs between the encounters.",
        equations=(
            (r"Lambert's problem: determination of the velocities $\mathbf{v}_1$ and $\mathbf{v}_2$ on the Keplerian arc that connects the positions $\mathbf{r}_1$ and $\mathbf{r}_2$ in the time of flight $\Delta t$ (Izzo, Section 2.1)",
             r"(\mathbf{r}_1,\ \mathbf{r}_2,\ \Delta t)\ \rightarrow\ (\mathbf{v}_1,\ \mathbf{v}_2)"),
            ("Launch energy and hyperbolic excess speed at arrival, from the velocities relative to the planet of departure and to the target (Curtis, eqs. 2.114 and 8.72)",
             r"C_3=|\mathbf{v}_1-\mathbf{v}_{\mathrm{planet}}|^2\,,\qquad v_\infty=|\mathbf{v}_2-\mathbf{v}_{\mathrm{target}}|"),
            (r"Impulsive manoeuvre from a circular parking orbit of radius $r$ to the departure hyperbola, with the gravitational parameter $\mu$ of the planet (Curtis, eqs. 8.40 to 8.42)",
             r"\Delta v=\sqrt{v_\infty^2+\frac{2\mu}{r}}-\sqrt{\frac{\mu}{r}}"),
            ("Turn angle of an unpowered flyby with the periapsis radius $r_p$ (Curtis, eqs. 2.100 and 8.38)",
             r"\sin\frac{\delta}{2}=\frac{1}{1+r_p v_\infty^2/\mu}"),
            (r"Axes of the B-plane, which contains the centre of the planet and is normal to the incoming asymptote (Walter, Section 9.5.3). $\mathbf{B}$ is the vector from the centre to the intersection with the "
             r"asymptote, $\hat{\mathbf{k}}$ is the pole of the ecliptic, and the magnitude of $\mathbf{B}$ is the aiming radius (Curtis, eq. 8.57)",
             r"\hat{\mathbf{S}}=\frac{\mathbf{v}_\infty^-}{v_\infty}\,,\quad \hat{\mathbf{T}}=\frac{\hat{\mathbf{S}}\times\hat{\mathbf{k}}}{|\hat{\mathbf{S}}\times\hat{\mathbf{k}}|}\,,"
             r"\quad \hat{\mathbf{R}}=\hat{\mathbf{S}}\times\hat{\mathbf{T}}\,,\quad |\mathbf{B}|=r_p\sqrt{1+\frac{2\mu}{r_p v_\infty^2}}"),
        ),
        steps=("Set the target and the launch window.",
               r"Press Find the flybys to evaluate all sequences of the selected planets, up to the given number of flybys, on a grid of dates; the sequences with the smallest total $\Delta v$ are listed and can be selected.",
               "Press Design trajectory and select a solution in the table.",
               "Press Choose a rocket for it to transfer the launch energy and the mass to the Rockets page.",
               "Open the tab Gravity assist for the computation of one flyby in eight steps, either of a past mission or of a solution from the tab Flybys."),
        read=("For a given launch vehicle, the payload mass increases as $C_3$ decreases.",
              "The optimisation is repeated from different initial points, and the title of the table states how many of the runs converged to the best solution. Their agreement is numerical evidence of a "
              "global minimum and not a proof. Search longer, next to the title, continues the search.",
              r"The arcs are patched conics. A $\Delta v$ should be recomputed in the ephemeris model before it is quoted to the metre per second."),
        sources=(f"{_CURTIS}, eqs. (2.100), (2.114), (8.38) to (8.42), (8.57) and (8.72)",
                 "Izzo, Revisiting Lambert's problem, Celest. Mech. Dyn. Astron. 121 (2015), Section 2.1",
                 "Walter, Astronautics, 3rd ed. (2018), Section 9.5.3, for the B-plane",
                 "Wales and Doye, J. Phys. Chem. A 101 (1997) 5111, for the search by basin hopping",
                 "Landau, Campagnola and Pellegrini, Star searches for patched-conic trajectories, J. Astronaut. Sci. 69 (2022) 1613"),
    ),
    "MoonToursPage": Theory(
        diagram="pump",
        what="In a tour of the moons of a planet, repeated flybys of a moon change the semi-major axis, the eccentricity and the inclination of the planetocentric orbit. The tour is computed in the "
             "patched-conic approximation.",
        equations=(
            (r"Planetocentric speed after a flyby, with the velocity $\mathbf{v}_M$ of the moon and the pump angle $\alpha$ between the hyperbolic excess velocity and $\mathbf{v}_M$ (law of cosines; the angle is defined "
             "in Campagnola et al., Section II)",
             r"v^2=v_M^2+v_\infty^2+2\,v_M v_\infty\cos\alpha"),
            ("Tisserand parameter, with $a$ in units of the radius of the moon's orbit (Strange and Longuski, eq. 1). The second equality holds for a circular orbit of the moon and follows from the law of cosines for the "
             "velocity relative to the moon. An unpowered flyby conserves the parameter in this approximation",
             r"T=\frac{1}{a}+2\sqrt{a(1-e^2)}\,\cos i=3-\frac{v_\infty^2}{v_M^2}"),
            (r"Turn angle of a flyby with the periapsis radius $r_p$ (Campagnola and Russell, Part 1, p. 464). It is largest for the smallest admissible $r_p$; $\mu_M$ is the gravitational parameter of the moon",
             r"\sin\frac{\delta}{2}=\frac{1}{1+r_p v_\infty^2/\mu_M}"),
            ("Resonance $p:q$, in which $p$ revolutions of the moon and $q$ revolutions of the spacecraft have the same duration, so that the next encounter occurs at the same point of the moon's orbit (Campagnola et al., "
             "Section II)",
             r"p\,T_{\mathrm{moon}}=q\,T_{\mathrm{spacecraft}}"),
        ),
        steps=("Choose the planet, the moon and the hyperbolic excess speed relative to it.",
               "Press Compute tour and examine the successive flybys.",
               "Use the Tisserand graph to identify the moons and the resonances that can be reached with this excess speed."),
        read=(r"Each contour of the Tisserand graph corresponds to a constant $v_\infty$ relative to one moon. An unpowered flyby changes the orbit along the contour, and the intersection of two contours indicates a "
              "transfer between two moons that is possible with respect to the energy; the phases of the moons are not considered (Strange and Longuski, pp. 10–11).",),
        sources=("Strange and Longuski, Graphical Method for Gravity-Assist Trajectory Design, J. Spacecr. Rockets 39 (2002), eq. (1) and pp. 10–11",
                 "Campagnola and Russell, Endgame Problem, Parts 1 and 2, J. Guid. Control Dyn. 33 (2010)",
                 "Campagnola, Buffington, Lam, Petropoulos and Pellegrini, Tour design techniques for the Europa Clipper mission, J. Guid. Control Dyn. 42 (2019) 2615, Section II"),
    ),
    "FramesPage": Theory(
        diagram="axes",
        what="The components of one vector are computed in two reference frames. The transformation is composed of elementary rotations about coordinate axes, and every step is given in symbols and in "
             "numbers. Synodic frames, which rotate with two bodies, are transformed to the inertial frame and to each other, either for circular orbits or with the positions of the bodies from the ephemeris at a given date.",
        equations=(
            ("Rotation of the axes about the third axis by the angle $a$ (Curtis, eq. 4.34)",
             r"R_3(a)=\begin{bmatrix}\cos a&\sin a&0\\-\sin a&\cos a&0\\0&0&1\end{bmatrix}"),
            ("Transformation from the inertial to the perifocal frame (Curtis, eq. 4.47)",
             r"C=R_3(\omega)\,R_1(i)\,R_3(\Omega)"),
            ("Inverse transformation: the inverse of a rotation matrix is its transpose (Curtis, eq. 4.31)",
             r"\mathbf{r}_{\mathrm{old}}=C^T\,\mathbf{r}_{\mathrm{new}}"),
            (r"Velocity relative to axes that rotate with the angular velocity $\omega$ (Curtis, eq. 1.66, solved for the relative velocity)",
             r"\mathbf{v}_{\mathrm{new}}=C\,\mathbf{v}_{\mathrm{old}}-\omega\times\mathbf{r}_{\mathrm{new}}"),
            (r"Axes of the synodic frame of two bodies at a given date, from the position $\mathbf{R}$ and the velocity $\mathbf{V}$ of the second body relative to the first (Dei Tos and Topputo, eq. 3)",
             r"\hat{\mathbf{x}}=\frac{\mathbf{R}}{L}\,,\quad\hat{\mathbf{z}}=\frac{\mathbf{R}\times\mathbf{V}}{h}\,,\quad\hat{\mathbf{y}}=\hat{\mathbf{z}}\times\hat{\mathbf{x}}\,,"
             r"\quad L=|\mathbf{R}|\,,\quad h=|\mathbf{R}\times\mathbf{V}|"),
            (r"Angular velocity of these axes in components along them, obtained by differentiation of the preceding equation, with the relative acceleration $\mathbf{A}$ of the second body",
             r"\omega=\left(\frac{L\,(\mathbf{A}\cdot\hat{\mathbf{z}})}{h},\ 0,\ \frac{h}{L^2}\right)"),
            (r"Nondimensional position and velocity in the synodic frame, with $\mathbf{q}$ in km along the synodic axes. The unit of length is the instantaneous distance $L$ and the unit of time is $1/\omega_z$ (Pavlak, eq. 2.58)",
             r"\xi=\frac{\mathbf{q}}{L}\,,\qquad\xi'=\frac{\dot{\mathbf{q}}-\dot{L}\,\xi}{\omega_z\,L}"),
        ),
        steps=("Choose a transformation and set the angles.",
               "For synodic frames, choose “Synodic frames, on a date”, the two frames and the date; Swap exchanges the two frames.",
               "Press Rotate the axes to display the elementary rotations in sequence.",
               "Enter the components of a vector, or paste a matrix in the second tab to compute its angles."),
        read=("The order of the factors is significant: the first rotation is the rightmost factor of the product.",
              "The convention is that of a passive rotation: the axes are rotated and the vector is unchanged. The matrix that rotates the vector by the same angle is the transpose.",
              "In a synodic frame at a given date both bodies are at rest although their distance varies, because all lengths are divided by the instantaneous distance."),
        sources=(f"{_CURTIS}, eq. (1.66) and Sections 4.5 and 4.6, eqs. (4.31)–(4.49)",
                 "Dei Tos and Topputo, Trajectory refinement of three-body orbits in the real solar system model, Adv. Space Res. 59 (2017) 2117, eqs. (1)–(3)",
                 f"{_PAVLAK}, eq. (2.58)",
                 f"{_KOON}, eqs. (5.3.15)–(5.3.21)",
                 "NAIF, SPICE Rotation Required Reading"),
    ),
    "CorrectionPage": Theory(
        diagram="shooting",
        what="A periodic orbit of the CR3BP is computed from an initial approximation by Newton's method, and the family of the orbit is computed by continuation. The matrices of every iteration "
             "are displayed, and their derivation follows below.",
        equations=_CR3BP + (
            (r"State transition matrix, integrated together with the trajectory; $A$ is the Jacobian matrix of the vector field (Koon et al., eq. 4.2.5; Parker and Anderson, eq. 2.14)", r"\dot{\Phi}=A(t)\,\Phi\,,\qquad\Phi(0)=I"),
            ("Constraints for an orbit that is symmetric with respect to the $xz$ plane: the initial velocity is normal to this plane, and the velocity at the next intersection, after half a period, must also be normal to it "
             "(Howell; Parker and Anderson, eqs. 2.38 to 2.43)", r"F(X)=(y,\ \dot{x},\ \dot{z})_{T/2}=0"),
            ("Newton's method for a square and regular Jacobian matrix $DF$ (Pavlak, eq. 3.8)", r"\Delta X=-DF^{-1}F"),
            (r"Pseudo-arclength continuation from the solution $U_k$ along the unit tangent $\hat{t}$ of the family with the step $\Delta s$ (Doedel et al., Section 2.1; Pavlak, eq. 3.66)", r"DF\,\hat{t}=0\,,\qquad(U-U_k)\cdot\hat{t}=\Delta s"),
            (r"Multiple shooting with $n$ arcs: the final state of each arc coincides with the initial state of the next one (Pavlak, Section 3.2.5), and the correction of minimum norm is applied, where "
             "$DF^{+}$ is the pseudo-inverse (Pavlak, eq. 3.12)",
             r"\varphi_{T/n}(\mathbf{x}_i)-\mathbf{x}_{i+1}=0\,,\qquad\Delta X=-DF^{+}F"),
        ),
        steps=("Choose a system and a family, or enter an initial guess.",
               "Move the slider through the iterations, and change the initial guess to examine its effect on the convergence.",
               "Open the corrected orbit in Periodic orbits, or copy it.",
               "In the tab Multiple shooting, vary the number of arcs and the error of the initial approximation to compare one arc with several."),
        read=(r"Near the solution the convergence is quadratic: each error is approximately proportional to the square of the preceding one, for example $10^{-2}$, $10^{-4}$, $10^{-8}$ (Pavlak, Section 3.1).",
              "For $z_0=0$ the orbit is planar."),
        sources=("Howell, Three-dimensional, periodic, ‘halo’ orbits, Celest. Mech. 32 (1984) 53–71",
                 f"{_PARKER}, eqs. (2.1)–(2.8), (2.14) and (2.38)–(2.43)",
                 f"{_KOON}, eqs. (2.3.8), (2.3.14) and (4.2.5)",
                 f"{_PAVLAK}, eqs. (3.8), (3.12) and (3.66)",
                 "Doedel et al., Computation of periodic solutions of conservative systems with application to the 3-body problem, Int. J. Bifurc. Chaos 13 (2003) 1353, Section 2.1"),
    ),
    "CR3BPPage": Theory(
        diagram="cr3bp",
        what="Families of periodic orbits near the libration points and about the smaller primary are computed in the CR3BP. For a selected orbit, the stability, the invariant manifolds, the cost of "
             "station-keeping, the neighbouring quasi-periodic orbits and a corresponding trajectory of the ephemeris model can be computed.",
        equations=_CR3BP + (
            ("Periodicity condition: an orbit that intersects the $xz$ plane perpendicularly at two different times is periodic, by the symmetry of the equations of motion (Parker and Anderson, eqs. 2.38 to 2.43)",
             r"F(X)=(y,\ \dot{x},\ \dot{z})\ \mathrm{at}\ T/2\ =0"),
            (r"Differential correction of minimum norm (Pavlak, eq. 3.12), with the state transition matrix $\Phi$ (Koon et al., eq. 4.2.5) and the pseudo-inverse $DF^{+}$ of the Jacobian matrix",
             r"\Delta X=-DF^{+}F\,,\qquad\dot{\Phi}=A(t)\,\Phi"),
            (r"Pseudo-arclength continuation along the unit tangent $\hat{t}$ of the family with the step $\Delta s$ (Pavlak, eq. 3.66)",
             r"(X-X_k)\cdot\hat{t}=\Delta s"),
            (r"Stability index from the eigenvalue $\lambda_{\max}$ of largest modulus of the monodromy matrix $\Phi(T,0)$ (Muralidharan, eq. 4.1, here with moduli). It agrees numerically with the index in the periodic-orbit "
             "catalogue of JPL. It is equal to 1 if all eigenvalues lie on the unit circle; in the case of repeated eigenvalues, this condition is necessary and not sufficient for linear stability",
             r"\nu=\frac{1}{2}\left(|\lambda_{\max}|+\frac{1}{|\lambda_{\max}|}\right)"),
            (r"Quasi-periodic orbits: the closed curve $\mathbf{v}(\theta)$ is invariant under the flow $\varphi_T$ over the time $T$ and is rotated by the angle $\rho$ (Gómez and Mondelo, eqs. 7 and 8)",
             r"\varphi_T(\mathbf{v}(\theta))=\mathbf{v}(\theta+\rho)"),
        ),
        steps=("Choose the system, the libration point or the smaller primary, and one of the families about it, and press Compute family.",
               "Select one orbit with the member slider, or by a click on a point in the Family tab.",
               "Compute its manifolds, add it to the tab Compare, or press Correct in the ephemeris model; the page Differential correction, under Learn, displays the computation of such an orbit.",
               "In the tab Station-keeping, set the navigation errors and the manoeuvre execution errors and press Compute the cost to run a Monte Carlo simulation.",
               "In the tab Quasi-periodic orbits, choose a size and press Compute the torus to compute the invariant torus about the selected orbit."),
        read=("Orbits that intersect the surface of a primary are omitted unless Omit orbits that intersect a primary is cleared, under More options.",
              r"The cost of station-keeping is the mean total $\Delta v$ of the simulated trajectories in the CR3BP. Solar radiation pressure and the differences between the CR3BP and the ephemeris model are not included and "
              "are additional contributions."),
        sources=("Szebehely, Theory of Orbits (1967)", "Howell, Three-dimensional, periodic, ‘halo’ orbits, Celest. Mech. 32 (1984) 53–71",
                 f"{_KOON}, Chapters 2, 4 and 6, eqs. (2.3.8), (2.3.14) and (4.2.5)",
                 f"{_PARKER}, eqs. (2.1)–(2.8) and (2.38)–(2.43)",
                 f"{_PAVLAK}, eqs. (3.12) and (3.66)",
                 "Muralidharan, PhD thesis, Purdue University (2021), eq. (4.1) and Chapter 5, and Parker and Anderson (2013), Section 6.6, for stability and station-keeping",
                 "Gómez and Mondelo, Physica D 157 (2001) 283, and Olikara, PhD thesis, University of Colorado Boulder (2016), for tori; further sources are given in the theory of the tab Quasi-periodic orbits"),
    ),
    "OrbitTransferPage": Theory(
        diagram="transfer",
        what="Impulsive transfers from a circular parking orbit to a halo, Lyapunov, distant retrograde or near-rectilinear halo orbit are computed in the CR3BP. The trajectories are propagated "
             "backwards in time, from the periodic orbit to the parking orbit.",
        equations=_CR3BP + (
            (r"Initial state of a trajectory of the stable manifold: displacement by $\varepsilon$ from the state $\mathbf{x}(\tau)$ of the orbit along the stable eigenvector $\mathbf{v}_s$ of the monodromy matrix, which is "
             "transported along the orbit with the state transition matrix (Parker and Anderson, eqs. 2.62 and 2.64; Howell, Barden and Lo, eq. 1)",
             r"\mathbf{x}=\mathbf{x}(\tau)\pm\varepsilon\,\mathbf{v}_s(\tau)\,,\qquad\Phi(T,0)\,\mathbf{v}_s=\lambda_s\,\mathbf{v}_s\,,\quad|\lambda_s|<1"),
            (r"Constraint on the arrival manoeuvre $\Delta\mathbf{v}_2$, applied at the state $\mathbf{x}_m$ of this trajectory: after propagation backwards in time, the periapsis radius equals the radius of the parking orbit, "
             "with the radius $R$ of the body and the altitude $h$",
             r"r_p(\mathbf{x}_m,\Delta\mathbf{v}_2)=R+h"),
            (r"Departure manoeuvre, parallel to the velocity, from the circular orbit of radius $r_p$; $v_p$ is the speed of the transfer trajectory at this point in the inertial frame, and the circular speed is that of Curtis, eq. 2.63",
             r"\Delta v_1=v_p-\sqrt{\frac{GM}{r_p}}"),
            (r"Optimisation problem: minimum total $\Delta v$ for a time of flight of at most $t_{\max}$",
             r"\min\ |\Delta\mathbf{v}_1|+|\Delta\mathbf{v}_2|\qquad t\leq t_{\max}"),
        ),
        steps=("Choose the system and the target orbit, or adopt the orbit of the page Periodic orbits.",
               "Choose the type of transfer, the altitude of the parking orbit and the maximum time of flight, and press Find transfers.",
               r"Select a transfer in the plot of total $\Delta v$ against time of flight, or in the table."),
        read=(r"Every transfer in the table has a smaller total $\Delta v$ than all transfers of shorter duration in the table.",
              "The results are local minima in the autonomous CR3BP. The gravitational perturbation of the Sun and the eccentricity of the Moon's orbit are not included.",
              "For the libration orbits near L1 and L2 of the Earth–Moon system that are examined by Parker and Anderson (Section 3.3.1), the stable manifold does not reach the Earth within two months of propagation. "
              "A manoeuvre is then required to enter the manifold."),
        sources=(f"{_PARKER}, eqs. (2.1)–(2.8), (2.62) and (2.64), and Section 3.3",
                 "Howell, Barden and Lo, J. Astronaut. Sci. 45(2) (1997) 161–178, eq. (1)",
                 f"{_KOON}, eqs. (2.3.8) and (2.3.14)",
                 f"{_CURTIS}, eq. (2.63)",
                 "Ueda, IAC-26-C1.7.1 (2026), for transfers to the Gateway orbit with a manoeuvre near the Moon"),
    ),
    "ManifoldStepsPage": Theory(
        diagram="manifold",
        what="The stable or the unstable manifold of a periodic orbit is computed from the monodromy matrix, its eigenvectors, a displacement along an eigenvector and the propagation to a Poincaré section. "
             "The numerical values of every step are displayed.",
        equations=_CR3BP + (
            ("State transition matrix, integrated together with the orbit (Koon et al., eq. 4.2.5), and its value after one period, the monodromy matrix $M$ (Koon et al., eq. 4.3.1)",
             r"\dot{\Phi}=A(t)\,\Phi\,,\qquad\Phi(0)=I\,,\qquad M=\Phi(T,0)"),
            (r"Eigenvalues of the monodromy matrix. Since $M$ is symplectic, they occur in reciprocal pairs, and one pair is equal to 1 for a periodic orbit of an autonomous system with a conserved quantity (Koon et al., Section 4.3)",
             r"M\,\mathbf{v}=\lambda\,\mathbf{v}\,,\qquad\left(\lambda,\ \frac{1}{\lambda}\right),\ (1,\ 1),\ \left(\lambda_3,\ \frac{1}{\lambda_3}\right)"),
            ("Transport of the eigenvector to another point of the orbit (Parker and Anderson, eqs. 2.62 and 2.63)",
             r"\mathbf{v}(\tau)=\Phi(\tau,0)\,\mathbf{v}(0)"),
            (r"Initial state of a trajectory of the manifold, with the displacement $\varepsilon$ in position. The eigenvector is divided by the norm of its position components $\mathbf{v}_r$ (Howell, Barden and Lo, eq. 1)",
             r"\mathbf{x}(\tau)\pm\varepsilon\,\frac{\mathbf{v}(\tau)}{|\mathbf{v}_r(\tau)|}"),
        ),
        steps=("Choose an orbit, the stable or the unstable manifold, and the branch.",
               "Go through the seven steps with the buttons or with Play.",
               "Press Look for connections to open the page on which intersections of two manifolds are computed."),
        read=(r"A smaller $\varepsilon$ reduces the error of the linear approximation, but increases the time in which the trajectory departs from the orbit (Parker and Anderson, Section 2.6.10). In the linear approximation, in which "
              r"the displacement is multiplied by $\lambda$ in every period, this time grows with $\ln(1/\varepsilon)$.",
              "All trajectories of the manifold have approximately the Jacobi constant of the orbit. In the planar problem two coordinates therefore determine the state on a section, on which the first intersection of the "
              "manifold is a closed curve (Koon et al., Chapter 3)."),
        sources=(f"{_KOON} (2011), Chapters 3 and 4, eqs. (2.3.8), (2.3.14), (4.2.5) and (4.3.1)",
                 f"{_PARKER}, eqs. (2.1)–(2.8) and Section 2.6.10",
                 "Howell, Barden and Lo, J. Astronaut. Sci. 45(2) (1997) 161–178, eq. (1)"),
    ),
    "IntegratorsPage": Theory(
        diagram="leapfrog",
        what="One orbit is computed with nine numerical integrators: eight methods with a fixed step and the same number of evaluations of the vector field, and DOP853 with a prescribed tolerance. "
             "The errors of the energy and of the position are compared as functions of time.",
        equations=(
            (r"Hamiltonian of the CR3BP with the origin at the larger primary; $\mathbf{q}=(x,y,z)$ is the position in the rotating frame and $\mathbf{p}$ the velocity relative to the larger primary in non-rotating axes. With the "
             r"barycentric coordinate $x-\mu$, substitution into the Jacobi constant $C$ yields $C=\mu^2-2H$",
             r"H=\frac{\mathbf{p}^2}{2}-(x\,p_y-y\,p_x)-\frac{1-\mu}{|\mathbf{q}|}-\frac{\mu}{|\mathbf{q}-\hat{\mathbf{x}}|}+\mu\,x\,,\qquad \mathbf{p}=\dot{\mathbf{q}}+\hat{\mathbf{z}}\times\mathbf{q}"),
            (r"Leapfrog step of size $h$ (Wisdom and Holman, pp. 1533–1534). The drift $D$ and the kick $K$ are the exact solutions for two parts of the Hamiltonian: the free motion in rotating axes, and the change of "
             r"$\mathbf{p}$ at constant $\mathbf{q}$ by the gravitational attraction",
             r"\Psi_h=D_{h/2}\,K_h\,D_{h/2}"),
            ("Method of fourth order, composed of three leapfrog steps (Yoshida; Bravetti et al., Proposition 7)",
             r"\Psi_{w_1h}\,\Psi_{w_0h}\,\Psi_{w_1h}\,,\qquad w_1=\frac{1}{2-2^{1/3}}\,,\quad w_0=1-2w_1"),
            (r"Condition for a symplectic step, where $M$ is the Jacobian matrix of the new state with respect to the previous one (Meyer and Offin, eq. 2.7 with multiplier 1)",
             r"M^{\mathsf{T}}J\,M=J\,,\qquad J=\begin{bmatrix}0&I\\-I&0\end{bmatrix}"),
        ),
        steps=("Choose an orbit and the number of revolutions.",
               "Set the number of evaluations of the vector field per revolution, which is the same for the eight methods with a fixed step; DOP853 is controlled by its tolerance.",
               "Compare the methods in the views Errors, Trajectory and Computational cost."),
        read=("For a symplectic method with a sufficiently small fixed step the energy error remains bounded in many cases, whereas it grows for the other methods (Rein and Spiegel, pp. 1424 and 1429).",
              "A small energy error does not imply a small position error, because an error along the orbit leaves the energy unchanged.",
              "On an unstable orbit the integration errors are amplified in every revolution, and the position error of every method becomes large after a few revolutions."),
        sources=("Meyer and Offin, Introduction to Hamiltonian Dynamical Systems and the N-Body Problem, 3rd ed. (2017), Section 2.1",
                 "Rein and Spiegel, Mon. Not. R. Astron. Soc. 446 (2015) 1424", "Yoshida, Phys. Lett. A 150 (1990) 262",
                 "Bravetti, Seri, Vermeeren and Zadra, Numerical integration in celestial mechanics: a case for contact geometry, arXiv:1909.02613 (2019), Proposition 7",
                 "Wisdom and Holman, Astron. J. 102 (1991) 1528"),
    ),
    "PoincarePage": Theory(
        diagram="islands",
        what="A Poincaré map of the planar CR3BP is computed for many trajectories with the same Jacobi constant, each of which is represented by its intersections with a section. The points of a quasi-periodic trajectory lie on "
             "invariant curves, and those of a chaotic trajectory are scattered over an area (Hénon). Of the resonant periodic orbits, the stable ones are at the centres of the islands and the unstable ones between the islands.",
        equations=_CR3BP + (
            (r"Section at the periapsis with respect to the larger primary (Ross and Scheeres, Section 5), with the position $\mathbf{r}$ relative to this primary, and the two coordinates of the map: the angle $\theta$ from the "
             r"direction of the smaller primary and the inverse of the osculating semi-major axis $a$, which follows from the vis-viva equation with the velocity in non-rotating axes",
             r"\mathbf{r}\cdot\dot{\mathbf{r}}=0\,,\ \ \frac{\mathrm{d}}{\mathrm{d}t}(\mathbf{r}\cdot\dot{\mathbf{r}})>0\,;\qquad\theta=\arctan\frac{y}{x+\mu}\,,\quad\frac{1}{a}=\frac{2}{r}-\frac{|\dot{\mathbf{r}}+\hat{\mathbf{z}}\times\mathbf{r}|^2}{1-\mu}"),
            ("Semi-major axis of the $p:q$ resonance, in which $p$ revolutions of the spacecraft and $q$ revolutions of the smaller primary have the same duration. It follows from Kepler's third law (Curtis, eq. 2.83) for the "
             "attraction of the larger primary alone",
             r"a_{p:q}=\left[(1-\mu)\,\frac{q^2}{p^2}\right]^{1/3}"),
            (r"The derivative $M$ of the return map at a periodic orbit preserves areas. The product of its two eigenvalues is therefore 1, and they are determined by the trace",
             r"\det M=1\,,\qquad\nu=\frac{\mathrm{tr}\,M}{2}\,,\qquad\lambda=\nu\pm\sqrt{\nu^2-1}"),
            ("Symmetry of the equations of motion (Koon et al., eq. 3.3.1). The stable manifold of a symmetric periodic orbit is the image of its unstable manifold under this transformation",
             r"(x,\,y,\,\dot{x},\,\dot{y},\,t)\rightarrow(x,\,-y,\,-\dot{x},\,\dot{y},\,-t)"),
        ),
        steps=("Choose the system and the Jacobi constant; the text below the constant states whether motion through the neighbourhoods of L1 and L2 is possible.",
               "Click a point of the map to propagate the trajectory with this initial state.",
               "Choose a resonance: circles mark its stable orbit, crosses its unstable orbit, and the curves are the manifolds of the unstable orbit.",
               "Zoom in and press Refine the visible region to resolve smaller islands."),
        read=("A trajectory cannot cross a closed invariant curve of the map. In the planar problem, motion that starts inside such a curve therefore remains inside it for all times.",
              "Trajectories enter and leave the neighbourhood of a resonance through the regions between the stable and the unstable manifolds of its unstable orbit, called lobes (Koon et al., Section 10.3). An intersection of the "
              "manifolds of two resonances corresponds to a ballistic trajectory from the neighbourhood of one to that of the other.",
              "The classification of a trajectory as regular or chaotic is based on a finite number of points. Near the boundary of an island, a longer integration can change the classification.",
              "The motion is restricted to the orbital plane of the primaries."),
        sources=(f"{_KOON} (2011), Chapters 2 and 3, eqs. (2.3.8), (2.3.14) and (3.3.1), and Section 10.3",
                 f"{_PARKER}, eqs. (2.1)–(2.8)",
                 "Hénon, Numerical exploration of the restricted problem VI, Astron. Astrophys. 9 (1970) 24, for surfaces of section of this kind",
                 "Ross and Scheeres, SIAM J. Appl. Dyn. Syst. 6 (2007) 576, Section 5, for the section at the periapsis",
                 f"{_CURTIS}, eq. (2.83)",
                 "JPL Three-Body Periodic Orbit Catalog, for the comparison of the resonant orbits"),
    ),
    "BurnSearchPage": Theory(
        diagram="valleys",
        what="An optimisation problem with one or two unknowns is considered as an introduction to trajectory optimisation. A single impulsive manoeuvre increases the semi-major axis of an orbit, and its "
             r"time and direction are determined such that $\Delta v$ is minimal.",
        equations=(
            ("Speed after the manoeuvre at the distance $r$, for the semi-major axis $a_2$ (Curtis, eq. 2.81)",
             r"v_2^2=GM\left(\frac{2}{r}-\frac{1}{a_2}\right)"),
            (r"Component of the manoeuvre along the unit vector $\mathbf{u}$, from the condition $|\mathbf{v}_1+\Delta v\,\mathbf{u}|=v_2$ with the velocity $\mathbf{v}_1$ before the manoeuvre",
             r"\Delta v=-\mathbf{v}_1\cdot\mathbf{u}\pm\sqrt{(\mathbf{v}_1\cdot\mathbf{u})^2+v_2^2-v_1^2}"),
            ("Iterations of the method of steepest descent with the step length $s$ and of Newton's method, for the cost function $J$ (for Newton's method see Betts, eqs. 11, 12 and 16)",
             r"\mathbf{x}_{k+1}=\mathbf{x}_k-s\,\frac{\nabla J}{|\nabla J|}\,,\qquad\mathbf{x}_{k+1}=\mathbf{x}_k-(\nabla^2J)^{-1}\,\nabla J"),
        ),
        steps=("Drag the spacecraft along its orbit, or click in the plot of the cost function, to choose an initial guess.",
               "Press Optimise, or One step.",
               "Choose an initial guess on the opposite side of the orbit and compare the final points of the iterations.",
               "Set the direction free, or increase the eccentricity of the orbit, and compare the results."),
        read=("A method based on the gradient usually converges to the local minimum in whose neighbourhood it is started. Differential evolution samples the whole domain, but requires more evaluations of the cost function.",
              "Interplanetary trajectories lead to optimisation problems with more unknowns and more local minima. The search on the page Interplanetary is therefore repeated from different initial points."),
        sources=("GODOT tutorials, Burn epoch and delta-v trade, European Space Agency (ESOC), for the problem and the data of the first orbit",
                 "Betts, Survey of numerical methods for trajectory optimization, J. Guid. Control Dyn. 21 (1998) 193, Section II",
                 "Storn and Price, J. Global Optimization 11 (1997) 341, for differential evolution",
                 f"{_CURTIS}, eq. (2.81) and Chapter 6"),
    ),
    "OwnTrajectoryPage": Theory(
        diagram="intervals",
        what="A trajectory from a file, a table or a CCSDS Orbit Ephemeris Message (OEM) is displayed in different reference frames. The dynamical model that reproduces the trajectory best and the "
             "velocity discontinuities that correspond to manoeuvres are determined.",
        equations=(
            (r"Definition of the relative error $q$ of a model: $\delta\mathbf{r}$ is the difference in position after the state at $t_k$ is propagated with the model to the time $t_{k+1}$ of a later state, and the denominator is the "
             "deviation of the trajectory from uniform rectilinear motion",
             r"q=\frac{|\delta\mathbf{r}|}{|\mathbf{r}_{k+1}-\mathbf{r}_k-\mathbf{v}_k\,(t_{k+1}-t_k)|}"),
            (r"Impulsive manoeuvre between two states: the trajectory propagated forwards from the first state and the one propagated backwards from the second state have the same position at the time $t_b$",
             r"\mathbf{r}^{\rightarrow}(t_b)=\mathbf{r}^{\leftarrow}(t_b)\,,\qquad\Delta\mathbf{v}=\mathbf{v}^{\leftarrow}(t_b)-\mathbf{v}^{\rightarrow}(t_b)"),
            (r"Equation of motion of the ephemeris model relative to the central body, with point masses at the positions $\mathbf{r}_j$ from the ephemeris DE440 (Pavlak, eq. 2.43)",
             r"\ddot{\mathbf{r}}=-\frac{GM}{r^3}\,\mathbf{r}+\sum_jGM_j\left(\frac{\mathbf{r}_j-\mathbf{r}}{|\mathbf{r}_j-\mathbf{r}|^3}-\frac{\mathbf{r}_j}{r_j^3}\right)"),
        ),
        steps=("Open a file with the button, from the menu, or by dragging it onto the window; an OEM file specifies its frame, time scale and units.",
               "For a table, verify the frame, the time scale and the unit of length on the left, which are proposed from the header and the magnitude of the values.",
               "Under Show, choose the frame and a model that is displayed together with the file.",
               "Save the states in the displayed frame as CSV or OEM."),
        read=(r"The value of $q$ is close to 0 for the correct model, and about 1 or larger if the units, the time scale or the central body are wrong. Wrong axes or a wrong date are detected only to the extent to which other "
              r"bodies and the oblateness deflect the trajectory: the corresponding values range from about $10^{-5}$ on a geostationary orbit to nearly 1 close to the Moon.",
              "A manoeuvre is reported where the velocity discontinuity is clearly larger than the median of the file and larger than 0.02 m/s. In files with rounded values small manoeuvres are not detected."),
        sources=("CCSDS 502.0-B, Orbit Data Messages, for the OEM format",
                 f"{_PAVLAK}, eq. (2.43)",
                 "Dei Tos and Topputo, Adv. Space Res. 59 (2017) 2117, for the synodic frames at a given date"),
    ),
    "ConnectionsPage": Theory(
        diagram="section",
        what="Trajectories that depart from one periodic orbit along its unstable manifold and approach another one, or the same one, along its stable manifold are computed. Such a heteroclinic or homoclinic connection "
             r"is ballistic, or requires one impulsive manoeuvre where the manifolds intersect in position only.",
        equations=_CR3BP + (
            (r"Unstable and stable eigenvectors of the monodromy matrix of the periodic orbit (Koon et al., Dynamical Systems, Section 4.3)",
             r"\Phi(T,0)\,v_u=\lambda\,v_u\,,\qquad\Phi(T,0)\,v_s=\lambda^{-1}v_s"),
            (r"Initial state of a trajectory of the manifold, displaced by $\varepsilon$ from the state $x_0$ of the orbit (Parker and Anderson, eqs. 2.64 and 2.65)",
             r"x=x_0\pm\varepsilon\,v"),
            (r"Connection on the Poincaré section, which is $x=1-\mu$ near the smaller primary and $y=0$, $x<-\mu$ in the interior and exterior regions: the two trajectories have the same position, and the difference of their "
             "velocities is the required manoeuvre",
             r"\Delta v=|\mathbf{v}_u-\mathbf{v}_s|"),
        ),
        steps=("Choose the two orbits and press Find connections.",
               "Click an intersection on the section to display the corresponding trajectory.",
               "Increase Section crossings to find connections with more revolutions about the smaller primary."),
        read=(r"For two planar orbits with the same Jacobi constant, both manifolds intersect the section in curves of a two-dimensional surface, so that transversal intersections with $\Delta v=0$ are possible. For "
              "three-dimensional orbits the section has four dimensions at a fixed Jacobi constant, two curves in general do not intersect, and a manoeuvre is required.",),
        sources=("Koon, Lo, Marsden and Ross, Heteroclinic connections between periodic orbits and resonance transitions in celestial mechanics, Chaos 10 (2000) 427–469",
                 "Gómez et al., Nonlinearity 17 (2004) 1571–1606",
                 f"{_KOON}, eqs. (2.3.8) and (2.3.14), and Section 4.3",
                 f"{_PARKER}, eqs. (2.1)–(2.8), (2.64) and (2.65)"),
    ),
    "CyclersPage": Theory(
        diagram="cr3bp",
        what=r"A cycler is a periodic orbit that repeatedly visits both primaries. A $(k_1,k_2)$ cycler intersects the half-line $y=0$, $x<-\mu$ with $\dot{y}<0$ exactly $k_1$ times and the half-line $y=0$, $x>1-\mu$ with "
             r"$\dot{y}>0$ exactly $k_2$ times in one period (Ross and Roberts-Tsoukkas 2025, Definition 1).",
        equations=_CR3BP + (
            (r"Search for symmetric orbits: the initial state $(x_0,0,0,\dot{y}_0)$ has the given Jacobi constant $C$, and the velocity at a later intersection with $y=0$ is perpendicular to the $x$ axis (Ross and "
             "Roberts-Tsoukkas 2025, eq. 11)",
             r"\dot{x}=0"),
            ("<b>Stability indices.</b> For a planar periodic orbit the linearised in-plane and out-of-plane motions are decoupled (Ross and Roberts-Tsoukkas 2026), and a stability index is defined for each of them."
             "<diagram>stability</diagram>"
             "The monodromy matrix $M$ maps a perturbation of the initial state to the perturbation after one period. For a planar orbit it consists of two blocks",
             r"\begin{aligned}\begin{pmatrix}\delta x\\\delta y\\\delta\dot{x}\\\delta\dot{y}\end{pmatrix}_{T}&=M_{\mathrm{plane}}\begin{pmatrix}\delta x\\\delta y\\\delta\dot{x}\\\delta\dot{y}\end{pmatrix}_{0}\\\begin{pmatrix}\delta z\\\delta\dot{z}\end{pmatrix}_{T}&=M_{z}\begin{pmatrix}\delta z\\\delta\dot{z}\end{pmatrix}_{0}\end{aligned}"),
            (r"The eigenvalues occur in reciprocal pairs $\lambda,1/\lambda$. The in-plane block has a double eigenvalue 1, which is associated with the direction of the flow and with the conservation of the Jacobi constant, so that "
             r"one nontrivial pair remains in each block (Ross and Roberts-Tsoukkas 2026, eq. 7). The expressions with the trace follow because the trace is the sum of the eigenvalues; Broucke, p. 22, uses the index $k=2\nu$",
             r"\nu=\frac{1}{2}\left(\lambda+\frac{1}{\lambda}\right)\,,\quad\nu_{\mathrm{plane}}=\frac{\mathrm{tr}\,M_{\mathrm{plane}}-2}{2}\,,\quad\nu_{\mathrm{vertical}}=\frac{\mathrm{tr}\,M_z}{2}"),
            (r"Solution of the preceding equation for $\lambda$. For $|\nu|<1$ the multipliers form a complex conjugate pair $e^{\pm i\alpha}$ on the unit circle, and the orbit is linearly stable if this holds for both indices. For "
             r"$|\nu|=1$ the multipliers coincide and the linear stability requires further analysis. For $|\nu|>1$ a perturbation along the unstable eigenvector is multiplied by $|\lambda_{\max}|$ in every period",
             r"\nu=\cos\alpha\quad(|\nu|<1)\,,\qquad |\lambda_{\max}|=|\nu|+\sqrt{\nu^2-1}\quad(|\nu|>1)"),
        ),
        steps=("Choose the system and the largest $k_1$ and $k_2$, and press Search cyclers.",
               "Select an orbit in the table to propagate and display it.",
               "In the animation, choose Manifold flow to display trajectories of the invariant manifolds of an unstable orbit.",
               "In the tab Ephemeris model, press Correct in the ephemeris model to correct the orbit by multiple shooting for ten initial epochs within one revolution of the smaller primary; the result is displayed in the "
               "Rotating frame or in the Inertial frame, and the Theory panel describes the method while this tab is open.",
               "Continue the family of the orbit to determine its stable members and their minimum altitude at the smaller primary."),
        read=("Close approaches to a primary increase the sensitivity of the orbit to its initial conditions. The minimum altitude should therefore be verified for every cycler.",
              "A continuous trajectory of the ephemeris model over a few periods does not imply stability over longer times.",),
        sources=("Ross and Roberts-Tsoukkas, AAS 25-621 (2025), Definition 1 and eqs. (11) and (15)",
                 "Ross and Roberts-Tsoukkas, Stable ballistic prograde cyclers in the three-body problem, Phys. Rev. E 114 (2026) L052201, eq. (7)",
                 "Broucke, Periodic orbits in the restricted three-body problem with Earth–Moon masses, JPL TR 32-1168 (1968), p. 22",
                 f"{_KOON}, eqs. (2.3.8) and (2.3.14)", f"{_PARKER}, eqs. (2.1)–(2.8)"),
    ),
    "ModelFidelityPage": Theory(
        diagram="cr3bp",
        what="One initial state is propagated in dynamical models of increasing fidelity. The distance between the trajectories as a function of time quantifies the interval in which a simpler model is a valid "
             "approximation.",
        equations=(
            (r"Elliptic restricted three-body problem in the rotating–pulsating frame, with the true anomaly $f$ of the primaries as independent variable, the eccentricity $e$ of their orbit and $\Omega$ as in the CR3BP "
             "(Szebehely, Section 10.3, eqs. 50′ and 50″)",
             r"\begin{aligned}x''-2y'&=\frac{\Omega_x}{1+e\cos f}\\y''+2x'&=\frac{\Omega_y}{1+e\cos f}\\z''&=\frac{\Omega_z-z\,e\cos f}{1+e\cos f}\end{aligned}"),
            ("Bicircular problem: acceleration due to a fourth body of mass $m_s$ on a circular orbit of radius $a_s$ about the barycentre of the primaries, in the units of the CR3BP (Koon et al., eqs. 5.3.1 to 5.3.3; Simó et al., "
             "pp. 344–345). The fourth body is the Sun for a planet and its moon, Jupiter for the Sun and a planet, and Saturn for the Sun and Jupiter",
             r"\mathbf{a}_4=-m_s\frac{\mathbf{r}-\mathbf{r}_s}{|\mathbf{r}-\mathbf{r}_s|^3}-\frac{m_s}{a_s^3}\,\mathbf{r}_s"),
            (r"Ephemeris model relative to the central body, with point masses at the positions $\mathbf{r}_k$ from the ephemeris DE440 (Pavlak, eq. 2.43)",
             r"\ddot{\mathbf{r}}=-\frac{\mu}{r^3}\,\mathbf{r}+\sum_k\mu_k\left(\frac{\mathbf{r}_k-\mathbf{r}}{|\mathbf{r}_k-\mathbf{r}|^3}-\frac{\mathbf{r}_k}{r_k^3}\right)"),
        ),
        steps=("Choose the orbit, the initial epoch and the duration.",
               "Press Compare the models and examine the distance between the trajectories.",
               "Under More options, choose Corrected in each model to correct the trajectory by multiple shooting in every model without manoeuvres; the distance from the CR3BP trajectory is then the displacement that this "
               "correction requires. If the correction in the ephemeris model does not converge, the masses of the bodies other than the primaries are increased from zero in four steps."),
        read=(r"On an unstable periodic orbit a small difference between two models is multiplied by the largest Floquet multiplier $\lambda$ in every period, in the linear approximation. A large final distance therefore reflects "
              "the sensitivity of the orbit to its initial conditions rather than the difference between the models.",),
        sources=("Szebehely, Theory of Orbits (1967), Section 10.3, eqs. (50′) and (50″), for the elliptic problem",
                 "Simó, Gómez, Jorba and Masdemont, The Bicircular Model near the Triangular Libration Points (1995), pp. 344–345",
                 f"{_KOON}, eqs. (5.3.1)–(5.3.3)", f"{_PAVLAK}, eq. (2.43)"),
    ),
    "LaunchVehiclePage": Theory(
        diagram="azimuth",
        what="The payload mass of launch vehicles is computed as a function of the launch energy that a trajectory requires, and it is compared with the mass of the spacecraft.",
        equations=(
            (r"Launch energy, with the speed $v$ at the distance $r$ on the departure hyperbola (Curtis, eqs. 2.113 and 2.114)",
             r"C_3=v_\infty^2=v^2-\frac{2\mu}{r}"),
            ("Rocket equation for one stage, with the specific impulse $I_{sp}$, the standard gravity $g_0$ and the initial and final masses $m_0$ and $m_f$ (Curtis, eq. 11.28)",
             r"\Delta v=g_0\,I_{sp}\,\ln\frac{m_0}{m_f}"),
            ("Definition of the relative mass margin",
             r"\frac{\mathrm{capacity\ at\ }C_3-\mathrm{spacecraft\ mass}}{\mathrm{spacecraft\ mass}}"),
            (r"Launch azimuth $\beta$ for the inclination $i$ from the latitude $\varphi$ (Curtis, eq. 6.24), without the velocity due to the rotation of the Earth",
             r"\sin\beta=\frac{\cos i}{\cos\varphi}"),
        ),
        steps=("Set the destination, or adopt $C_3$ and the mass from a designed trajectory.",
               "Read the table, in which the launch vehicles with sufficient payload mass are listed first.",
               "Select a launch vehicle to display its payload curve, its fairing and the source of the data."),
        read=("Between the published points the payload mass is interpolated linearly. The published values are intended for preliminary studies and are not a commitment of the launch provider.",),
        sources=("Payload user's guides and web pages of the launch providers, listed with each launch vehicle",
                 f"{_CURTIS}, eqs. (2.113), (2.114), (6.24) and (11.28)"),
    ),
}


def theory_html(cls_name: str, live: str = "", lesson: bool = False, diagram: str | None = None, title: str = "") -> str:
    """Text of the panel for tex.MathView: formulas between dollar signs. `live` is the part with the numbers of the page;
    in a lesson it comes first and the general part is folded."""
    t = THEORY.get(cls_name)
    if t is None:
        return live
    diagram = t.diagram if diagram is None else diagram
    picture = f"<diagram>{diagram}</diagram>" if diagram else ""
    general = "".join(f"<p style='margin:5px 0 0 0;'>{name}</p>$${eq}$$" for name, eq in t.equations)
    if lesson:
        out = [picture, live, section("General equations", True), f"<p>{t.what}</p>", general]
    else:
        out = [f"<p>{t.what}</p>", picture]
        if title:
            out += [section(title), live]
        out += [section("Governing equations"), general]
        if live and not title:
            out += [section("Numerical values for the current inputs"), live]
    if cls_name == "CorrectionPage":
        from .correction_page import mathematics_html
        out.append(mathematics_html())
    if t.read:
        out.append(section("Interpretation of the results", lesson))
        out += [f"<p style='margin:2px 0;'>{s}</p>" for s in t.read]
    out.append(section("Use of this page", True))
    out.append("<ol style='margin:2px 0 6px 18px;'>" + "".join(f"<li>{s}</li>" for s in t.steps) + "</ol>")
    if t.sources:
        out.append(section("Sources", True))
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
        self.view.set_math(theory_html(self.cls_name, live.source() if live else "", bool(live and live.first), live.diagram if live else None,
                                       live.title if live else ""))
        self._name()
        if top:
            self.view.verticalScrollBar().setValue(0)
