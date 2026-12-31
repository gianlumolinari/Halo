"""The short text at the top of the inputs of each page: what the object is, and how it is computed."""

BACKGROUND = {
    "SolarSystemAtlasPage": "The planets, moons, asteroids and comets with their sizes, orbits and gravity. The orbits are ellipses from published "
                            "elements; the positions on a date come from the JPL ephemeris DE440.",
    "MissionsPage": "Real missions, flown again from the trajectory files of their navigation teams (SPICE kernels). The path is read from the file, "
                    "not computed. Flybys are the closest points to each body along it.",
    "PapersPage": "Explore the equations and reproduce selected figures. Four examples compare computed quantities with reference values. The Earth–Moon cycler example plots three representative orbits.",
    "OwnTrajectoryPage": "A trajectory from a file, computed by any program. Its states are read and turned into other frames. For the comparison, "
                         "Halo flies the first state again in its own models and measures the distance to the file. Refine finds the nearest trajectory of another model.",
    "OrbitBasicsPage": "A bound Keplerian orbit is an ellipse. Six orbital elements describe its size, shape, orientation and orbital phase. The gravity term J₂ causes secular precession of the node and periapsis.",
    "TransferPage": "A flight between planets is made of arcs round the Sun. Lambert's problem gives the arc between two positions in a given time. "
                    "A search over the dates finds the smallest total of launch energy and burns; flybys bend the path for free.",
    "MoonToursPage": "A tour uses flybys of moons to change an orbit round the planet almost without fuel. A flyby turns the velocity relative to the "
                     "moon but keeps its size v∞, so the possible orbits lie on curves of the Tisserand graph.",
    "FramesPage": "The same vector has different components in different axes. A change of axes is a product of rotations about single axes, a 3 × 3 "
                  "matrix. For frames that turn, the velocity also gains a term from the turning.",
    "CorrectionPage": "Few starts give an orbit that closes. Differential correction begins with a guess, flies it, measures the error at the end and "
                      "uses the state transition matrix to find the change of the start that removes it.",
    "CR3BPPage": "Differential correction finds a periodic orbit in the rotating frame. Continuation traces nearby members of its family. A nontrivial Floquet multiplier outside the unit circle indicates linear instability.",
    "OrbitTransferPage": "A transfer from a parking orbit to a periodic orbit near a libration point. The path is flown backwards from the orbit, with a "
                         "burn there or along its stable manifold, until it touches the parking orbit; the difference in speed is the second burn.",
    "ManifoldStepsPage": "Paths that leave an unstable periodic orbit form its unstable manifold; those that arrive form the stable one. They begin with a "
                         "tiny step from the orbit along an eigenvector of the monodromy matrix and are then flown forwards or backwards.",
    "IntegratorsPage": "Equations of motion are solved in small steps. Methods differ in the error of each step and in what they conserve. Here they fly "
                       "the same orbit with the same number of evaluations, and the errors are compared.",
    "PoincarePage": "A Poincaré map marks only the points where orbits cross a plane, always at the same energy. A periodic orbit gives a few points, an "
                    "ordered one a curve, a chaotic one a cloud. Each orbit is flown for hundreds of crossings. The coloured points belong to "
                    "the path that is drawn beside the map.",
    "BurnSearchPage": "The cheapest burn to reach a target orbit depends on where and in which direction it is made. The page computes the cost for every "
                      "choice, shows it as a landscape, and an optimiser walks down to the lowest point.",
    "ConnectionsPage": "The unstable manifold of one orbit can meet the stable manifold of another: a path that joins them for free, or with a small burn. "
                       "Both are flown to a common plane (a section), where the curves are searched for points in common.",
    "CyclersPage": "A ballistic cycler repeatedly visits both bodies without thrust. For the symmetric planar examples, the two indices describe in-plane and out-of-plane perturbations. Green rows satisfy |ν| &lt; 1 for both indices. Equality is a boundary case. The 2025 paper considers only the planar index.",
    "ModelFidelityPage": "The same start flown in models from simple to complete: two bodies on circles, on ellipses, with the Sun, and the real motion of "
                         "the JPL ephemeris. The growing distance between the paths shows how long the simple model can be trusted.",
    "LaunchVehiclePage": "Characteristic energy C₃ is twice the specific geocentric two-body energy. It is negative for bound trajectories and equals the squared excess speed for hyperbolic escape. Compare payload capacity with spacecraft mass.",
}
EPHEMERIS = ("In the CR3BP the two bodies move on circles. Here they follow their real orbits, and other bodies pull too. The orbit is cut into short arcs, "
             "each one is placed at its date, and Newton's method moves them until they join without a burn.")
