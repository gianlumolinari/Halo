"""The short text at the top of the inputs of each page: the object of the page and the method of computation."""

BACKGROUND = {
    "SolarSystemAtlasPage": "Physical and orbital data of the planets, moons, asteroids and comets. The orbits are drawn from published osculating elements; "
                            "the positions at an epoch are taken from the JPL ephemeris DE440.",
    "MissionsPage": "Trajectories of space missions, read from the SPICE kernels of their navigation teams. The states are those of the files and are not "
                    "computed here. A flyby is a local minimum of the distance to a body along the trajectory.",
    "PapersPage": "Equations and selected figures of published papers. Four examples compare computed quantities with reference values. The Earth–Moon cycler example shows three representative orbits.",
    "OwnTrajectoryPage": "A trajectory computed by any program is read from a file and transformed to other reference frames. For comparison, the initial state is "
                         "propagated in the dynamical models of Halo and the distance to the file is evaluated. Refine computes a neighbouring trajectory in another model.",
    "OrbitBasicsPage": "A bound Keplerian orbit is an ellipse. Six orbital elements describe its size, shape, orientation and orbital phase. The zonal harmonic J₂ causes secular precession of the node and periapsis.",
    "TransferPage": "An interplanetary trajectory is approximated by heliocentric conic arcs. Lambert's problem determines the arc between two positions for a given "
                    "time of flight. The dates are optimised for the smallest total Δv; a gravity assist changes the heliocentric velocity without propellant.",
    "MoonToursPage": "A moon tour changes the orbit about a planet by successive flybys of its moons. A flyby rotates the velocity relative to the moon and "
                     "preserves its magnitude v∞, so that the attainable orbits lie on contours of constant v∞ in the Tisserand graph.",
    "FramesPage": "The components of a vector depend on the reference frame. The transformation between two frames is a rotation matrix, composed of elementary "
                  "rotations about coordinate axes. Between rotating frames the velocity contains an additional term, the product of angular velocity and position.",
    "CorrectionPage": "Differential correction computes a periodic orbit from an initial approximation. The initial state is propagated, the constraint violation is "
                      "evaluated at the final state, and the state transition matrix yields the correction of the initial state.",
    "CR3BPPage": "Differential correction determines a periodic orbit in the rotating frame. Continuation computes neighbouring members of its family. A nontrivial Floquet multiplier outside the unit circle indicates linear instability.",
    "OrbitTransferPage": "A transfer from a parking orbit to a periodic orbit near a libration point. The trajectory is propagated backwards from the periodic orbit, after "
                         "an insertion manoeuvre or along the stable manifold, until it is tangent to the parking orbit, where the departure manoeuvre is computed.",
    "ManifoldStepsPage": "The unstable manifold of a periodic orbit consists of the trajectories that approach it backwards in time, the stable manifold of those that approach "
                         "it forwards in time. Both are initialised by a small displacement along an eigenvector of the monodromy matrix.",
    "IntegratorsPage": "Numerical integrators differ in their local truncation error and in the invariants that they preserve. The same orbit is integrated by several "
                       "methods with an equal number of evaluations of the vector field, and the errors are compared.",
    "PoincarePage": "A Poincaré map records the intersections of trajectories with a surface of section at a fixed Jacobi constant. A periodic orbit appears as a finite set of "
                    "points, a quasi-periodic one as a closed curve, a chaotic one as a scattered set. The highlighted points belong to the trajectory beside the map.",
    "BurnSearchPage": "The Δv required to reach a target orbit depends on the position and the direction of the manoeuvre. The cost function is evaluated on a grid, "
                      "displayed as a surface, and minimised numerically from a selected starting point.",
    "ConnectionsPage": "An intersection of the unstable manifold of one orbit with the stable manifold of another defines a heteroclinic connection. Both manifolds are "
                       "propagated to a common surface of section. Where the velocities differ, an impulsive manoeuvre at the common position joins the arcs.",
    "CyclersPage": "A ballistic cycler repeatedly visits both primaries without manoeuvres. For the symmetric planar examples, the two indices describe in-plane and out-of-plane perturbations. Green rows satisfy |ν| &lt; 1 for both indices. Equality is a boundary case. The 2025 paper considers only the planar index.",
    "ModelFidelityPage": "One initial state is propagated in models of increasing fidelity: the circular and the elliptic restricted three-body problem, models with the Sun, and "
                         "the ephemeris model. The distance between the solutions as a function of time quantifies the validity of the simpler models.",
    "LaunchVehiclePage": "Characteristic energy C₃ is twice the specific geocentric two-body energy. It is negative for bound trajectories and equals the squared excess speed for hyperbolic escape. Compare payload capacity with spacecraft mass.",
}
EPHEMERIS = ("The CR3BP assumes circular orbits of the primaries. In the ephemeris model the positions of the primaries and of the perturbing bodies are functions of the epoch. "
             "The periodic orbit is divided into arcs, transformed to the epoch of each arc and corrected by multiple shooting until the arcs are continuous in position and velocity.")
