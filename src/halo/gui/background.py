"""The short text at the top of the inputs of each page: what the object is, and how it is computed."""

BACKGROUND = {
    "SolarSystemAtlasPage": "The planets, moons, asteroids and comets with their sizes, orbits and gravity. The orbits are ellipses from published "
                            "elements; the positions on a date come from the JPL ephemeris DE440.",
    "MissionsPage": "Real missions, flown again from the trajectory files of their navigation teams (SPICE kernels). The path is read from the file, "
                    "not computed. Flybys are the closest points to each body along it.",
    "PapersPage": "Published results, computed again here. The page solves the problem of the paper with its data and sets each number beside the "
                  "one that was printed.",
    "OwnTrajectoryPage": "A trajectory from a file, computed by any program. Its states are read and turned into other frames. For the comparison, "
                         "Halo flies the first state again in its own models and measures the distance to the file.",
    "OrbitBasicsPage": "An orbit round one body is an ellipse, given by six numbers: size, shape, three angles and the place on it. The path follows "
                       "from Kepler's laws. The flattening of the planet (J2) slowly turns the ellipse.",
    "TransferPage": "A flight between planets is made of arcs round the Sun. Lambert's problem gives the arc between two positions in a given time. "
                    "A search over the dates finds the smallest total of launch energy and burns; flybys bend the path for free.",
    "MoonToursPage": "A tour uses flybys of moons to change an orbit round the planet almost without fuel. A flyby turns the velocity relative to the "
                     "moon but keeps its size v∞, so the possible orbits lie on curves of the Tisserand graph.",
    "FramesPage": "The same vector has different components in different axes. A change of axes is a product of rotations about single axes, a 3 × 3 "
                  "matrix. For frames that turn, the velocity also gains a term from the turning.",
    "CorrectionPage": "Few starts give an orbit that closes. Differential correction begins with a guess, flies it, measures the error at the end and "
                      "uses the state transition matrix to find the change of the start that removes it.",
    "CR3BPPage": "In the axes that turn with two bodies, some orbits close on themselves. Each one is found by correcting a guess until it closes, and "
                 "its neighbours follow by continuation: together they form a family. The stability index says if a small error grows (|ν| > 1) or "
                 "stays small (|ν| ≤ 1).",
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
    "CyclersPage": "A cycler is a periodic orbit that passes both bodies again and again without burns. It starts at a right angle on the line between "
                   "them; a search changes the start until it crosses the line at a right angle again. <b>ν in plane</b> and <b>ν vertical</b> tell what "
                   "a small push does, within the orbital plane or out of it: up to 1 in size the spacecraft stays near, above 1 it leaves. "
                   "Green rows are stable in both.",
    "ModelFidelityPage": "The same start flown in models from simple to complete: two bodies on circles, on ellipses, with the Sun, and the real motion of "
                         "the JPL ephemeris. The growing distance between the paths shows how long the simple model can be trusted.",
    "LaunchVehiclePage": "The launch energy C3 is the square of the speed left after escaping from the Earth. Each rocket carries less mass as C3 grows. The "
                         "table compares published capacities with the mass of the spacecraft.",
}
EPHEMERIS = ("In the CR3BP the two bodies move on circles. Here they follow their real orbits, and other bodies pull too. The orbit is cut into short arcs, "
             "each one is placed at its date, and Newton's method moves them until they join without a burn.")
