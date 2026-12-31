"""Direction cosine matrices (DCMs), written out in terms of the angles and in numbers.

    from halo.rotations import Sequence
    s = Sequence.of("313", ["Ω", "i", "ω"])
    s.symbolic()                      # the nine elements as text, multiplied out
    s.matrix([0.3, 0.9, 1.2])         # the same matrix in numbers

Convention, the one of Vallado, Curtis and SPICE's `eul2m`: a rotation turns the axes and leaves the vector where it
is, so its matrix takes the components of a vector in the old axes to those in the new axes, r_new = C r_old.

    R1(a) = [1 0 0; 0 c s; 0 -s c]    R2(a) = [c 0 -s; 0 1 0; s 0 c]    R3(a) = [c s 0; -s c 0; 0 0 1]

A sequence is written in the order in which the axes are turned: "313" with (Ω, i, ω) is C = R3(ω) R1(i) R3(Ω), the
first rotation standing on the right, next to the vector.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EULER_SEQUENCES = ("121", "123", "131", "132", "212", "213", "231", "232", "312", "313", "321", "323")


def elementary(axis: int, angle: float) -> np.ndarray:
    """R1, R2 or R3 of an angle [rad]."""
    c, s = np.cos(angle), np.sin(angle)
    i, j = {1: (1, 2), 2: (2, 0), 3: (0, 1)}[axis]
    R = np.eye(3)
    R[i, i] = R[j, j] = c
    R[i, j], R[j, i] = s, -s
    return R


def skew(w) -> np.ndarray:
    """[w]x, with skew(w) @ r = w x r."""
    x, y, z = w
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


# ------------------------------------------------------------------ products written out
# An expression is a sum of products: {("cos Ω", "sin i"): coefficient, …}, the factors sorted by the order of the rotations.
def _times(p, q):
    out = {}
    for a, x in p.items():
        for b, y in q.items():
            out[a + b] = out.get(a + b, 0) + x * y
    return {k: v for k, v in out.items() if v}


def _plus(p, q):
    out = dict(p)
    for k, v in q.items():
        out[k] = out.get(k, 0) + v
    return {k: v for k, v in out.items() if v}


def symbolic_elementary(axis: int, name: str, offset: int = 0, sign: int = 1):
    """The elementary matrix as a 3 x 3 list of expressions. offset = 90: the angle is 90° + name; -90: 90° - name.
    sign = -1: the angle is -name."""
    c, s = {(f"cos {name}",): 1}, {(f"sin {name}",): 1}
    neg = lambda p: {k: -v for k, v in p.items()}  # noqa: E731
    if offset == 90:                     # cos(90° + a) = -sin a, sin(90° + a) = cos a
        c, s = neg(s), c
    elif offset == -90:                  # cos(90° - a) = sin a, sin(90° - a) = cos a
        c, s = s, c
    elif sign < 0:                       # cos(-a) = cos a, sin(-a) = -sin a
        s = neg(s)
    i, j = {1: (1, 2), 2: (2, 0), 3: (0, 1)}[axis]
    R = [[{(): 1} if a == b else {} for b in range(3)] for a in range(3)]
    R[i][i], R[j][j], R[i][j], R[j][i] = c, c, s, neg(s)
    return R


def multiply(A, B):
    out = [[{} for _ in range(3)] for _ in range(3)]
    for a in range(3):
        for b in range(3):
            for k in range(3):
                out[a][b] = _plus(out[a][b], _times(A[a][k], B[k][b]))
    return out


def terms(p):
    """[(factors, coefficient)] in the order in which an expression is written."""
    return sorted(p.items(), key=lambda kv: (len(kv[0]), -kv[1]))


def text(p) -> str:
    """An expression as text: 'cos ω cos Ω − sin ω cos i sin Ω'."""
    if not p:
        return "0"
    s = ""
    for k, v in terms(p):
        body = " ".join(k) or "1"
        s += (("−" if v < 0 else "") if not s else (" − " if v < 0 else " + ")) + (body if abs(v) == 1 else f"{abs(v)} {body}")
    return s


GREEK = {"Ω": r"\Omega", "ω": r"\omega", "θ": r"\theta", "ε": r"\varepsilon", "λ": r"\lambda", "φ": r"\varphi", "α": r"\alpha", "β": r"\beta",
         "γ": r"\gamma", "ν": r"\nu"}


WORDS = {"Ω": "RAAN", "ω": "omega", "θ": "theta", "ε": "epsilon", "λ": "longitude", "φ": "latitude", "α": "alpha", "β": "beta", "γ": "gamma",
         "ν": "nu", "i": "inc"}                                 # names for programs


def tex(p) -> str:
    """An expression in LaTeX."""
    word = lambda q: "\\{} {}".format(q[:3], GREEK.get(q[4:], q[4:]))  # noqa: E731
    if not p:
        return "0"
    s = ""
    for k, v in terms(p):
        body = r"\,".join(word(q) for q in k) or "1"
        s += ("-" if v < 0 else "+" if s else "") + (body if abs(v) == 1 else f"{abs(v)}{body}")
    return s


def matrix_tex(rows) -> str:
    """Rows of LaTeX elements as a matrix."""
    return r"\begin{bmatrix}" + r"\\".join("&".join(r) for r in rows) + r"\end{bmatrix}"


def evaluate(p, values) -> float:
    """An expression in numbers; values = {name: angle in rad}."""
    f = {"cos": np.cos, "sin": np.sin}
    return float(sum(v * np.prod([f[q.split(" ", 1)[0]](values[q.split(" ", 1)[1]]) for q in k]) for k, v in p.items()))


# ------------------------------------------------------------------ sequences
@dataclass
class Turn:
    axis: int                            # 1, 2 or 3
    name: str                            # symbol of the angle
    offset: int = 0                      # 90: the axes turn through 90° + angle; -90: through 90° - angle
    what: str = ""                       # what the turn does
    sign: int = 1                        # -1: the axes turn through -angle

    def full(self, angle):
        """The angle through which the axes turn [rad]."""
        return self.sign * angle if self.offset == 0 else np.pi / 2 + (angle if self.offset == 90 else -angle)

    def label(self):
        a = f"90° + {self.name}" if self.offset == 90 else f"90° − {self.name}" if self.offset == -90 else "−" * (self.sign < 0) + self.name
        return f"R{'₁₂₃'[self.axis - 1]}({a})"

    def angle_tex(self):
        """The angle of the turn in LaTeX: 90^\\circ+\\lambda."""
        before = {90: r"90^\circ+", -90: r"90^\circ-"}.get(self.offset, "-" if self.sign < 0 else "")
        return before + GREEK.get(self.name, self.name)

    def tex(self):
        return f"R_{self.axis}({self.angle_tex()})"

    def symbolic(self):
        return symbolic_elementary(self.axis, self.name, self.offset, self.sign)


@dataclass
class Sequence:
    turns: list = field(default_factory=list)              # in the order in which the axes are turned

    @classmethod
    def of(cls, axes: str, names):
        return cls([Turn(int(a), n) for a, n in zip(axes, names)])

    def product(self) -> str:
        """'R₃(ω) R₁(i) R₃(Ω)': the last rotation on the left."""
        return " ".join(t.label() for t in reversed(self.turns))

    def product_tex(self) -> str:
        return r"\,".join(t.tex() for t in reversed(self.turns))

    def steps(self, angles):
        """[(turn, its matrix, the product up to it)] in the order of the turns."""
        C, out = np.eye(3), []
        for t, a in zip(self.turns, angles):
            R = elementary(t.axis, t.full(a))
            C = R @ C
            out.append((t, R, C.copy()))
        return out

    def matrix(self, angles) -> np.ndarray:
        return self.steps(angles)[-1][2] if self.turns else np.eye(3)

    def expressions(self):
        P = [[{(): 1} if a == b else {} for b in range(3)] for a in range(3)]
        for t in self.turns:
            P = multiply(t.symbolic(), P)
        return P

    def symbolic(self):
        """The nine elements of the product as text."""
        return [[text(p) for p in row] for row in self.expressions()]


# ------------------------------------------------------------------ back from a matrix
def euler_angles(C, axes: str):
    """(first, second, third angle [rad], singular) of a DCM for a sequence in the order of the turns.

    C = R_c(third) R_b(second) R_a(first). The second angle is in [0, π] when the first and last axis are the same,
    in [-π/2, π/2] otherwise. At the ends of that range the first and the last axis are parallel: only the sum or the
    difference of the two angles is defined, and the third is set to zero (gimbal lock)."""
    C = np.asarray(C, float)
    a, b, c = (int(q) - 1 for q in axes)
    e = 1.0 if (b - a) % 3 == 1 else -1.0                  # +1 when a, b follow each other in the order 1, 2, 3, 1
    if a == c:
        k = 3 - a - b
        second = np.arctan2(np.hypot(C[a, b], C[a, k]), C[a, a])
        if np.sin(second) > 1e-9:
            return np.arctan2(C[a, b], -e * C[a, k]), second, np.arctan2(C[b, a], e * C[k, a]), False
        return np.arctan2(e * C[b, k], C[b, b]), second, 0.0, True
    second = np.arctan2(e * C[c, a], np.hypot(C[c, b], C[c, c]))
    if np.cos(second) > 1e-9:
        return np.arctan2(-e * C[c, b], C[c, c]), second, np.arctan2(-e * C[b, a], C[a, a]), False
    return np.arctan2(e * C[b, c], C[b, b]), second, 0.0, True


def axis_angle(C):
    """(unit axis, angle in [0, π]): the single rotation of the axes equal to C. The axis has the same components in both frames."""
    q = quaternion(C)
    n = np.linalg.norm(q[1:])
    if n < 1e-15:
        return np.array([0.0, 0.0, 1.0]), 0.0
    return q[1:] / n, float(2.0 * np.arctan2(n, q[0]))


def quaternion(C):
    """(q0, q1, q2, q3) with the scalar first and q0 >= 0; q = (cos θ/2, axis sin θ/2) of the rotation of the axes."""
    C = np.asarray(C, float)
    q = np.array([1 + C[0, 0] + C[1, 1] + C[2, 2], 1 + C[0, 0] - C[1, 1] - C[2, 2],
                  1 - C[0, 0] + C[1, 1] - C[2, 2], 1 - C[0, 0] - C[1, 1] + C[2, 2]])
    k = int(np.argmax(q))
    r = {0: [q[0], C[1, 2] - C[2, 1], C[2, 0] - C[0, 2], C[0, 1] - C[1, 0]],
         1: [C[1, 2] - C[2, 1], q[1], C[0, 1] + C[1, 0], C[0, 2] + C[2, 0]],
         2: [C[2, 0] - C[0, 2], C[0, 1] + C[1, 0], q[2], C[1, 2] + C[2, 1]],
         3: [C[0, 1] - C[1, 0], C[0, 2] + C[2, 0], C[1, 2] + C[2, 1], q[3]]}[k]
    r = np.array(r) / np.linalg.norm(r)
    return r if r[0] >= 0 else -r


# ------------------------------------------------------------------ frames that turn
def state_matrix(C, omega) -> np.ndarray:
    """6 x 6 matrix of position and velocity for new axes that turn at omega [rad/s], in components of the new axes.

    r' = C r and v' = C v - omega x (C r), so the lower left block is -[omega]x C, the derivative of C."""
    C = np.asarray(C, float)
    M = np.zeros((6, 6))
    M[:3, :3] = M[3:, 3:] = C
    M[3:, :3] = -skew(omega) @ C
    return M


# ------------------------------------------------------------------ the frames of the lesson
OBLIQUITY = np.radians(84381.448 / 3600.0)                 # J2000 mean obliquity [rad]: IAU 1976, used by SPICE for ECLIPJ2000
EARTH_RATE = 7.292115e-5                                   # rad/s, WGS 84


@dataclass
class Case:
    key: str
    title: str
    question: str
    turns: list
    angles: list                         # default values [deg], in the order of the turns
    ranges: list                         # [(lowest, highest)] of the sliders [deg]
    names: tuple                         # (old axes, new axes)
    vector: tuple                        # an example: components in the old axes
    unit: str = "km"                     # LU: units of the old synodic frame, the velocity in LU/TU
    velocity: tuple | None = None        # for rotating frames, in the old axes [km/s]
    rate: float | None = None            # rate of the last turn [rad/s]
    note: str = ""


CASES = [
    Case("perifocal", "Inertial → orbit plane", "Components of a position vector in the perifocal frame of an orbit, with x towards perigee.",
         [Turn(3, "Ω", what="about z until x coincides with the line of nodes"), Turn(1, "i", what="about the line of nodes into the orbital plane"),
          Turn(3, "ω", what="about the orbit normal until x points to perigee")],
         [40, 55, 70], [(0, 360), (0, 180), (0, 360)], ("X, Y, Z inertial (J2000)", "P, Q, W: perigee, 90° ahead, normal"),
         (4000.0, 5000.0, 3000.0),
         note="The transpose of this matrix transforms a state computed in the orbital plane to the inertial axes. This is the last step in the conversion of orbital elements to a state vector."),
    Case("rsw", "Inertial → radial, along-track, normal", "Components of a relative position in the radial, along-track and normal directions of a satellite.",
         [Turn(3, "Ω", what="about z until x coincides with the line of nodes"), Turn(1, "i", what="about the line of nodes into the orbital plane"),
          Turn(3, "u", what="about the orbit normal until x points to the satellite")],
         [40, 55, 110], [(0, 360), (0, 180), (0, 360)], ("X, Y, Z inertial (J2000)", "R, S, W: radial, along-track, normal"),
         (0.4, -1.1, 0.7),
         note=r"The angle $u=\omega+\nu$ is the argument of latitude. The axes rotate with the satellite; the matrix refers to one instant, and only a position vector is transformed here."),
    Case("ecliptic", "Equator → ecliptic", "Components of a direction vector relative to the plane of the Earth's orbit.",
         [Turn(1, "ε", what="about x, the direction of the vernal equinox, which lies in both planes")],
         [float(np.degrees(OBLIQUITY))], [(0, 45)], ("X, Y, Z mean equator (J2000)", "x, y, z ecliptic (J2000)"), (0.6, 0.7, 0.3), "AU",
         note=r"$\varepsilon=84381.448''=23.4393^\circ$ is the obliquity of the ecliptic at J2000 that defines the frame ECLIPJ2000 in SPICE."),
    Case("earthfixed", "Inertial → Earth-fixed", "Position and velocity of a satellite relative to the rotating Earth.",
         [Turn(3, "θ", what="about the axis of the Earth until x lies in the meridian plane of Greenwich")],
         [100], [(0, 360)], ("X, Y, Z inertial", "x, y, z fixed to the Earth, x at Greenwich"), (42164.0, 0.0, 0.0), "km",
         (0.0, 3.0747, 0.0), EARTH_RATE,
         note=r"The angle $\theta$ is the sidereal angle of Greenwich. Precession, nutation and polar motion are neglected. The precession of the vernal equinox amounts to about "
              r"$1.4^\circ$ per century (Curtis, Section 4.2, p. 188)."),
    Case("enu", "Earth-fixed → east, north, up", "Direction from a ground station to a satellite in the local horizontal axes of the station.",
         [Turn(3, "λ", 90, "about the axis of the Earth until x points east at the station"),
          Turn(1, "φ", -90, "about the east axis until z points to the zenith")],
         [12.5, 41.9], [(-180, 180), (-90, 90)], ("x, y, z fixed to the Earth", "E, N, U: east, north, up at the station"),
         (1500.0, 800.0, 1200.0),
         note=r"$\lambda$ is the longitude and $\varphi$ the latitude of the station. The vector is the position of the satellite relative to the station, and the elevation follows from $\sin(\mathrm{elevation})=U/|\mathbf{r}|$."),
    Case("rotating", "Inertial → Earth–Moon, circular", "State of a spacecraft in the synodic frame of the Earth–Moon circular restricted three-body problem.",
         [Turn(3, "θ", what="about the normal to the orbit of the Moon until x points from the Earth to the Moon")],
         [35], [(0, 360)], ("X, Y, Z inertial, Earth at the origin, Z normal to the orbit of the Moon", "the Earth–Moon synodic frame, x from the Earth to the Moon"),
         (350000.0, 150000.0, 40000.0), "km", (-0.45, 0.85, 0.05), 1.0 / 382981.289129055,
         note=r"The angle is $\theta=n\,t$ with the constant mean motion $n$ of the circular restricted three-body problem (CR3BP). Both primaries are at rest in this frame, in which the "
              "CR3BP has equilibrium points and periodic orbits. The eccentricity and the inclination of the lunar orbit are neglected; they are included in “Synodic frames, on a date”."),
    Case("em_se", "Earth–Moon → Sun–Earth, circular", "State of a spacecraft near the Moon in the synodic frame of the Sun–Earth circular restricted three-body problem.",
         [Turn(3, "θ", what="about the common normal of both orbits, from the direction of the Moon back to the direction away from the Sun", sign=-1)],
         [50], [(0, 360)], ("the Earth–Moon synodic frame, x from the Earth to the Moon", "the Sun–Earth synodic frame, x away from the Sun"),
         (1.12, 0.03, -0.05), "LU", (0.01, 0.17, 0.02), 1.0 / 5022642.925476969 - 1.0 / 382981.289129055,
         note=r"The two circular orbits are assumed to be coplanar. The orbital plane of the Moon is inclined by about $5.1^\circ$ to the ecliptic (Curtis, Table A.1), and both distances vary "
              "with time. The transformation with the positions of the bodies from the ephemeris DE440 is given in “Synodic frames, on a date”."),
    Case("euler", "Any three rotations", "Dependence of the direction cosine matrix on the sequence of the rotations, and singularity of a sequence.",
         [Turn(3, "α"), Turn(2, "β"), Turn(1, "γ")], [40, 30, 50], [(-180, 180), (-180, 180), (-180, 180)],
         ("x, y, z", "x‴, y‴, z‴"), (1.0, 0.0, 0.0), "",
         note="Rotations do not commute: the same three angles applied in a different sequence yield a different matrix. When the axes of the first and of the last rotation become "
              "parallel, the matrix depends only on the sum or the difference of the two angles, and one degree of freedom is lost (gimbal lock)."),
]


def case(key: str) -> Case:
    return next(c for c in CASES if c.key == key)
