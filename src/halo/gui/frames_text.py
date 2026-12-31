"""The derivations of the page Frames and rotations: every step in symbols, then with the numbers of the page.

`lesson_html` for one change of axes, `date_html` for synodic and inertial frames on a date, `inverse_html` for the angles
of a given matrix. The text is HTML with LaTeX for tex.MathView.
"""
from __future__ import annotations

import re

import numpy as np

from .. import rotations as R
from .tex import section
from .theme import THEMES


# ------------------------------------------------------------------ numbers
def number(v, digits=6):
    v = 0.0 if abs(v) < 0.5 * 10**-digits else float(v)
    return f"{v:.{digits}f}"


def listed(v, digits=6):
    """The numbers of a vector in one line of LaTeX."""
    return r",\ ".join("{" + number(x, digits) + "}" for x in v)


def numbers(M, digits=6):
    """A matrix or a column of numbers in LaTeX."""
    M = np.asarray(M, float)
    return R.matrix_tex([[number(q, digits) for q in np.atleast_1d(row)] for row in M])


def digits_for(*vectors):
    return 3 if max(np.abs(np.concatenate(vectors)).max(), 0.0) >= 100 else 6


def power(v, digits=1):
    """A number as mantissa and power of ten."""
    if v == 0:
        return "0"
    m, e = f"{v:.{digits}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def _paren(s):
    return f"({s})" if s.startswith("-") else s


def _signed(parts):
    """Terms [(negative, text)] as a sum."""
    return "".join(("-" if neg else "+" if k else "") + s for k, (neg, s) in enumerate(parts))


def dot(a, b, da=6, db=6):
    """a1 b1 + a2 b2 + a3 b3 in numbers."""
    parts = []
    for p, q in zip(a, b):
        s = number(p, da)
        parts.append((s.startswith("-"), rf"{s.lstrip('-')}\cdot{_paren(number(q, db))}"))
    return _signed(parts)


def add(*v, digits=6):
    """v1 + v2 + ... in numbers."""
    parts = [number(x, digits) for x in v]
    return _signed([(s.startswith("-"), s.lstrip("-")) for s in parts])


# ------------------------------------------------------------------ the page of text
class Text:
    def __init__(self, theme):
        self.t, self.out = THEMES[theme], []

    def title(self, s):
        self.out.append(f"<p style='margin:0 0 4px 0; font-size:16px;'><b>{s}</b></p>")

    def head(self, s, more=True):
        """A section. With `more` only its title is shown until it is clicked."""
        self.out.append(section(s, more))

    def par(self, s):
        self.out.append(f"<p style='margin:0 0 6px 0; line-height:20px;'>{s}</p>")

    def eq(self, s):
        self.out.append(f"$${s}$$")

    def lines(self, rows):
        self.eq(r"\begin{aligned}" + r"\\".join(rows) + r"\end{aligned}")

    def html(self):
        return "".join(self.out)


XYZ = ("x", "y", "z")
HAT = tuple(rf"\hat{{\mathbf{{{q}}}}}" for q in XYZ)
TURNS = {1: (1, 2, 0), 2: (2, 0, 1), 3: (0, 1, 2)}             # axis: (first axis that moves, second, the one that stands still)


def _row(row, names):
    """One row of a symbolic matrix times three symbols; elements that are zero are left out."""
    s = ""
    for p, q in zip(row, names):
        if not p:
            continue
        c = R.tex(p)
        c = f"({c})" if len(p) > 1 else c
        s += ("+" if s and not c.startswith("-") else "") + (q if c == "1" else f"-{q}" if c == "-1" else rf"{c}\,{q}")
    return s or "0"


def _row_numbers(row, values, v, digits):
    """The same with numbers."""
    parts = []
    for p, q in zip(row, v):
        if not p:
            continue
        if p == {(): 1}:
            s = number(q, digits)
            parts.append((s.startswith("-"), s.lstrip("-")))
        else:
            s = number(R.evaluate(p, values), 6)
            parts.append((s.startswith("-"), rf"{s.lstrip('-')}\cdot{_paren(number(q, digits))}"))
    return _signed(parts) or "0"


def _factor(p, first=False):
    s = R.tex(p)
    return f"({s})" if len(p) > 1 or (s.startswith("-") and not first) else s


def _element(A, B, j, k):
    """Row j of A times column k of B, all three products."""
    return "+".join(rf"{_factor(A[j][m], m == 0)}\cdot {_factor(B[m][k])}" for m in range(3))


def _element_numbers(p, values):
    """An element in the numbers of its sines and cosines."""
    if not p:
        return "0"
    parts = []
    for k, c in R.terms(p):
        f = [_paren(number(R.evaluate({(q,): 1}, values), 6)) for q in k] or ["1"]
        parts.append((c < 0, r"\cdot".join(([] if abs(c) == 1 else [str(abs(c))]) + f)))
    return _signed(parts)


def _of(angle):
    """The argument of a sine or cosine: brackets only around a sum or a sign."""
    return f"({angle})" if angle.startswith(("-", "9")) else f" {angle}"


def _same(row):
    """A row with a single 1: the component is copied."""
    return [p for p in row if p] == [{(): 1}]


def _nine(name, A, B, P):
    return [rf"{name}_{{{j + 1}{k + 1}}}&={_element(A, B, j, k)}={R.tex(P[j][k])}" for j in range(3) for k in range(3)]


def _cross(w, r, digits):
    return numbers(np.cross(w, r), digits)


# ------------------------------------------------------------------ pieces used by several cases
def _idea(T):
    T.head("Components of one vector in two orthonormal frames")
    T.par(r"A vector is independent of the axes in which it is expressed, whereas its components depend on them (Curtis, eq. (4.27)). Let "
          r"$\hat{\mathbf{x}},\hat{\mathbf{y}},\hat{\mathbf{z}}$ be the right-handed, orthonormal unit vectors of the old axes and "
          r"$\hat{\mathbf{x}}',\hat{\mathbf{y}}',\hat{\mathbf{z}}'$ those of the new axes. The same vector $\mathbf{r}$ is then expressed in both sets as")
    T.eq(r"\mathbf{r}=x\,\hat{\mathbf{x}}+y\,\hat{\mathbf{y}}+z\,\hat{\mathbf{z}}=x'\,\hat{\mathbf{x}}'+y'\,\hat{\mathbf{y}}'+z'\,\hat{\mathbf{z}}'")
    T.par(r"Taking the scalar product of both sides with $\hat{\mathbf{x}}'$ leaves only $x'$ on the right-hand side, because "
          r"$\hat{\mathbf{x}}'\cdot\hat{\mathbf{x}}'=1$ and $\hat{\mathbf{y}}'\cdot\hat{\mathbf{x}}'=\hat{\mathbf{z}}'\cdot\hat{\mathbf{x}}'=0$. "
          r"The same operation with $\hat{\mathbf{y}}'$ and $\hat{\mathbf{z}}'$ yields the other two components:")
    T.lines([rf"{q}'&=({h}'\cdot\hat{{\mathbf{{x}}}})\,x+({h}'\cdot\hat{{\mathbf{{y}}}})\,y+({h}'\cdot\hat{{\mathbf{{z}}}})\,z" for q, h in zip(XYZ, HAT)])
    T.par("In matrix notation these three equations read")
    T.eq(r"\begin{bmatrix}x'\\y'\\z'\end{bmatrix}=C\begin{bmatrix}x\\y\\z\end{bmatrix}\,,\qquad C="
         + R.matrix_tex([[rf"{h}'\cdot{g}" for g in HAT] for h in HAT]))
    T.par("The scalar product of two unit vectors is the cosine of the angle between them, and $C$ is therefore called the direction cosine matrix (Curtis, eq. (4.23)). "
          "Each row of $C$ contains one of the new unit vectors, expressed in the old axes.")


def _turn(T, k, turn, angle, before, seen, first="x"):
    """One elementary rotation: from the rotated unit vectors to its matrix and to the new components. Returns them."""
    a, b, c = TURNS[turn.axis]
    ang = turn.angle_tex()
    full = float(turn.full(angle))
    M, rows, values = R.elementary(turn.axis, full), turn.symbolic(), {turn.name: angle}
    old = [rf"{h}_{{{k}}}" for h in HAT]
    new = [rf"{h}_{{{k + 1}}}" for h in HAT]
    what = turn.what or f"about the axis {XYZ[c]}"
    T.par(rf"The axes are rotated {what}, by the angle ${ang}={number(np.degrees(full), 4)}^\circ$.")
    known = seen.get(turn.axis)
    if known is None:
        T.par(rf"The axis ${old[c]}$ is the axis of rotation and remains unchanged. The axis ${old[a]}$ is rotated towards ${old[b]}$, so that ${new[a]}$ has the component "
              rf"$\cos{_of(ang)}$ along ${old[a]}$ and the component $\sin{_of(ang)}$ along ${old[b]}$. The vector ${new[b]}$ lies $90^\circ$ ahead of ${new[a]}$ in the same plane, "
              rf"and its components are $\cos(90^\circ+a)=-\sin a$ and $\sin(90^\circ+a)=\cos a$ with $a={ang}$. The new unit vectors are therefore")
        moved = [None] * 3
        moved[a] = rf"{new[a]}&=\cos{_of(ang)}\,{old[a]}+\sin{_of(ang)}\,{old[b]}"
        moved[b] = rf"{new[b]}&=-\sin{_of(ang)}\,{old[a]}+\cos{_of(ang)}\,{old[b]}"
        moved[c] = rf"{new[c]}&={old[c]}"
        T.lines(moved)
        seen[turn.axis] = k + 1
    else:
        T.par(rf"This is again a rotation about the axis ${XYZ[c]}$, as in rotation {known}: the axis ${old[c]}$ remains unchanged and ${old[a]}$ is rotated towards ${old[b]}$.")
    if turn.offset:
        s = "" if turn.offset == 90 else "-"
        n = turn.angle_tex().replace(r"90^\circ+", "").replace(r"90^\circ-", "")
        T.par(rf"For this angle, $\cos({ang})={'-' if turn.offset == 90 else ''}\sin{n}$ and $\sin({ang})=\cos{n}$. Both relations follow from the addition theorems "
              rf"$\cos(p{'+' if not s else '-'}q)=\cos p\,\cos q{'-' if not s else '+'}\sin p\,\sin q$ and "
              rf"$\sin(p{'+' if not s else '-'}q)=\sin p\,\cos q{'+' if not s else '-'}\cos p\,\sin q$ with $p=90^\circ$.")
    elif turn.sign < 0:
        n = turn.angle_tex().lstrip("-")
        T.par(rf"The rotation is in the negative sense, and $\cos(-{n})=\cos{n}$ and $\sin(-{n})=-\sin{n}$.")
    comp = [f"{q}_{{{k}}}" for q in XYZ]
    out = [f"{q}_{{{k + 1}}}" for q in XYZ]
    T.par("The new components are the scalar products of the vector with the new unit vectors:")
    T.lines([rf"{out[j]}&=\mathbf{{r}}\cdot{new[j]}={_row(rows[j], comp)}" for j in range(3)])
    T.par(rf"In matrix form this is the elementary rotation matrix $R_{turn.axis}$ (Curtis, eq. (4.{31 + turn.axis})), given here in symbols and in numbers:")
    T.eq(rf"{turn.tex()}={R.matrix_tex([[R.tex(p) for p in row] for row in rows])}={numbers(M)}")
    after = M @ before
    d = digits_for(before, after)
    T.par("For the vector given on this page, the new components are")
    T.lines([rf"{out[j]}&={_row_numbers(rows[j], values, before, d)}" + ("" if _same(rows[j]) else f"={number(after[j], d)}") for j in range(3)])
    return after


def _product(T, sequence, angles, vector):
    """The product of the elementary rotations, two matrices at a time, element by element."""
    turns, n = sequence.turns, len(sequence.turns)
    T.head("The product of the elementary rotations")
    T.par("Each rotation is applied to the components obtained from the preceding one:")
    T.eq(r"\,,\qquad ".join(rf"\mathbf{{r}}_{{{k + 1}}}={t.tex()}\,\mathbf{{r}}_{{{k}}}" for k, t in enumerate(turns)))
    T.par("Substituting the first relation into the second" + (" and the second into the third" if n == 3 else "") + " yields")
    nested = r"\mathbf{r}_0"
    for t in turns:
        nested = rf"{t.tex()}\,\mathbf{{r}}_0" if nested == r"\mathbf{r}_0" else rf"{t.tex()}\left({nested}\right)"
    T.eq(rf"\mathbf{{r}}_{{{n}}}={nested}=C\,\mathbf{{r}}_0\,,\qquad C={sequence.product_tex()}")
    T.par("The matrix product is associative but not commutative. The matrix of the first rotation therefore stands on the right, adjacent to the vector, and the order of "
          "the factors is the reverse of the order of the rotations (Schaub and Junkins, eq. (3.20)).")
    P = turns[0].symbolic()
    for k, t in enumerate(turns[1:], 1):
        last = k == n - 1
        name, right = ("C" if last else "A"), (turns[0].tex() if k == 1 else "A")
        T.par((f"The two matrices on the right are multiplied first, $A={t.tex()}\\,{right}$. " if n == 3 and k == 1 else f"The remaining product is $C={t.tex()}\\,{right}$. " if n == 3 else
               f"The product is $C={t.tex()}\\,{right}$. ") + ("The element $A_{jk}$" if not last else "The element $C_{jk}$")
              + " is the product of row $j$ of the left matrix and column $k$ of the right matrix:")
        Q = R.multiply(t.symbolic(), P)
        T.lines(_nine(name, t.symbolic(), P, Q))
        T.eq(rf"{name}={R.matrix_tex([[R.tex(p) for p in row] for row in Q])}")
        P = Q
    values = {t.name: a for t, a in zip(turns, angles)}
    C = sequence.matrix(angles)
    T.par("For the angles given on this page, the sines and cosines are")
    T.lines([rf"\cos {R.GREEK.get(q, q)}&={number(np.cos(a), 6)}\,,\qquad\sin {R.GREEK.get(q, q)}={number(np.sin(a), 6)}" for q, a in values.items()])
    T.par("Substituting these values, the nine elements of $C$ become")
    T.lines([rf"C_{{{j + 1}{k + 1}}}&={_element_numbers(P[j][k], values)}" + (f"={number(C[j, k])}" if sum(len(q) for q in P[j][k]) > 1 else "") for j in range(3) for k in range(3)])
    T.eq(f"C={numbers(C)}")
    new = C @ vector
    d = digits_for(vector, new)
    T.par("A single multiplication by $C$ is equivalent to the successive rotations. Each new component is the product of a row of $C$ and the column of the old components:")
    T.lines([rf"{XYZ[j]}_{{{n}}}&=C_{{{j + 1}1}}\,x_0+C_{{{j + 1}2}}\,y_0+C_{{{j + 1}3}}\,z_0={dot(C[j], vector, 6, d)}={number(new[j], d)}" for j in range(3)])


def _velocity(T, C, w, r0, v0, r1, old, new, turn, angle):
    """The velocity relative to axes that rotate about z at w [rad/s]; r0, v0 in the old and r1 in the new axes."""
    v1 = C @ v0 - np.cross([0, 0, w], r1)
    T.head("The velocity relative to the rotating axes")
    T.par(rf"The new axes rotate, so that the components ${old}$ and the matrix $C$ both depend on time. The first component is $C_{{11}}x_0+C_{{12}}y_0+C_{{13}}z_0$, and its derivative "
          r"by the product rule is $C_{11}\dot{x}_0+\dot{C}_{11}x_0+\ldots$ The same holds for the other two components, and in matrix form")
    T.eq(rf"{new}=C\,{old}\quad\Rightarrow\quad\dot{{\mathbf{{r}}}}_1=C\,\dot{{\mathbf{{r}}}}_0+\dot{{C}}\,{old}")
    T.par(rf"Let $a$ denote the angle of rotation, here $a={turn.angle_tex()}$, and let $\omega=\dot{{a}}={power(w, 9)}$ rad/s be its rate. By the chain rule, "
          r"$d(\cos a)/dt=-\omega\,\sin a$ and $d(\sin a)/dt=\omega\,\cos a$, so that differentiation of each element gives")
    T.eq(r"C=\begin{bmatrix}\cos a&\sin a&0\\-\sin a&\cos a&0\\0&0&1\end{bmatrix}\quad\Rightarrow\quad"
         r"\dot{C}=\begin{bmatrix}-\omega\,\sin a&\omega\,\cos a&0\\-\omega\,\cos a&-\omega\,\sin a&0\\0&0&0\end{bmatrix}")
    T.par(r"The first row of $\dot{C}$ equals $\omega$ times the second row of $C$, and the second row equals $-\omega$ times the first. The derivative is therefore a product of "
          r"a skew-symmetric matrix and $C$ (Schaub and Junkins, eq. (3.27)):")
    T.eq(r"\dot{C}=\begin{bmatrix}0&\omega&0\\-\omega&0&0\\0&0&0\end{bmatrix}C=-[\omega]_\times C\,,\qquad"
         r"[\omega]_\times=\begin{bmatrix}0&-\omega&0\\\omega&0&0\\0&0&0\end{bmatrix}")
    T.par(rf"The product of $[\omega]_\times$ and a column is the cross product with the angular velocity vector $\omega=(0,0,\omega_z)$, whose third component $\omega_z$ is denoted by "
          rf"$\omega$ in the matrix. Since $C\,{old}={new}$,")
    T.eq(rf"\dot{{C}}\,{old}=-[\omega]_\times\,{new}=-\omega\times{new}=-\begin{{bmatrix}}0\cdot z_1-\omega\,y_1\\\omega\,x_1-0\cdot z_1\\0\cdot y_1-0\cdot x_1\end{{bmatrix}}"
         r"=\begin{bmatrix}\omega\,y_1\\-\omega\,x_1\\0\end{bmatrix}")
    T.par(rf"A point at rest in the old axes has the velocity $-\omega\times{new}$ relative to the rotating axes, which explains the negative sign. Substitution into the first equation "
          "of this section gives the velocity relative to the rotating axes, in agreement with the transport theorem (Schaub and Junkins, eq. (3.22); Curtis, eq. (1.66)):")
    T.eq(rf"\dot{{\mathbf{{r}}}}_1=C\,\dot{{\mathbf{{r}}}}_0-\omega\times{new}")
    Cv = C @ v0
    T.par("The numerical values of the rotated velocity and of the rotation term, both in km/s, are")
    rows, values = turn.symbolic(), {turn.name: angle}
    T.lines([rf"(C\,\dot{{\mathbf{{r}}}}_0)_{q}&={_row_numbers(rows[j], values, v0, 6)}" + ("" if _same(rows[j]) else f"={number(Cv[j])}") for j, q in enumerate(XYZ)])
    T.lines([rf"\omega\,y_1&={_paren(power(w, 6))}\cdot{_paren(number(r1[1], 3))}={number(w * r1[1])}",
             rf"-\omega\,x_1&=-{_paren(power(w, 6))}\cdot{_paren(number(r1[0], 3))}={number(-w * r1[0])}"])
    T.lines([rf"\dot{{x}}_1&={add(Cv[0], w * r1[1])}={number(v1[0])}\ \mathrm{{km/s}}",
             rf"\dot{{y}}_1&={add(Cv[1], -w * r1[0])}={number(v1[1])}\ \mathrm{{km/s}}",
             rf"\dot{{z}}_1&={number(v1[2])}\ \mathrm{{km/s}}"])
    return v1


def _six(T, C, w):
    T.head("The transformation of the state and of its covariance")
    T.par(r"Position and velocity transform together with one $6\times6$ matrix (block form as in Pavlak, eq. (2.51)). Writing the two results one above the other gives")
    T.eq(r"\begin{aligned}\mathbf{r}_1&=C\,\mathbf{r}_0+0\cdot\dot{\mathbf{r}}_0\\\dot{\mathbf{r}}_1&=-[\omega]_\times C\,\mathbf{r}_0+C\,\dot{\mathbf{r}}_0\end{aligned}"
         r"\quad\Rightarrow\quad\begin{bmatrix}\mathbf{r}_1\\\dot{\mathbf{r}}_1\end{bmatrix}=M\begin{bmatrix}\mathbf{r}_0\\\dot{\mathbf{r}}_0\end{bmatrix}\,,"
         r"\qquad M=\begin{bmatrix}C&0\\-[\omega]_\times C&C\end{bmatrix}")
    T.par(r"The transformation is linear, and a small error $\delta\mathbf{X}_0$ of the state is therefore mapped by the same matrix, $\delta\mathbf{X}_1=M\,\delta\mathbf{X}_0$. Let the "
          r"covariance matrix $P$ be the expected value of $\delta\mathbf{X}\,\delta\mathbf{X}^T$ for an error with zero mean, denoted by an overbar. The matrix $M$ is deterministic and can be "
          "taken out of the expected value, which yields the linear covariance mapping (Luo and Yang, eq. (16), there with a state transition matrix and an additional noise term):")
    T.eq(r"P_1=\overline{M\,\delta\mathbf{X}_0\,(M\,\delta\mathbf{X}_0)^T}=M\,\overline{\delta\mathbf{X}_0\,\delta\mathbf{X}_0^T}\,M^T=M\,P_0\,M^T")


def _back(T, C, r0, r1, n, moving=False):
    T.head("The inverse transformation and two numerical checks")
    T.par(r"The element $jk$ of $C\,C^T$ is the scalar product of the rows $j$ and $k$ of $C$, that is, of two of the new unit vectors. It equals $1$ for $j=k$ and $0$ otherwise, "
          r"because the new axes are orthonormal. Hence $C\,C^T=I$, and the inverse of $C$ is its transpose (Curtis, eqs. (4.25) and (4.26)):")
    T.eq(rf"\mathbf{{r}}_{{{n}}}=C\,\mathbf{{r}}_0\quad\Rightarrow\quad C^T\mathbf{{r}}_{{{n}}}=C^TC\,\mathbf{{r}}_0=\mathbf{{r}}_0")
    d = digits_for(r0, r1)
    T.lines([rf"{XYZ[k]}_0&=C_{{1{k + 1}}}\,x_{{{n}}}+C_{{2{k + 1}}}\,y_{{{n}}}+C_{{3{k + 1}}}\,z_{{{n}}}={dot(C[:, k], r1, 6, d)}={number(C[:, k] @ r1, d)}" for k in range(3)])
    if moving:
        T.par(r"For the velocity, the rotation term is added to both sides, and the result is multiplied by $C^T$ from the left:")
        T.eq(r"C\,\dot{\mathbf{r}}_0=\dot{\mathbf{r}}_1+\omega\times\mathbf{r}_1\quad\Rightarrow\quad\dot{\mathbf{r}}_0=C^T\left(\dot{\mathbf{r}}_1+\omega\times\mathbf{r}_1\right)")
    T.par("The first check uses the magnitude of the vector, which is invariant under a rotation:")
    T.lines([rf"|\mathbf{{r}}_0|&=\sqrt{{{_squares(r0, d)}}}={number(np.linalg.norm(r0), d)}",
             rf"|\mathbf{{r}}_{{{n}}}|&=\sqrt{{{_squares(r1, d)}}}={number(np.linalg.norm(r1), d)}"])
    T.par(rf"The second check concerns the matrix. The largest element of $C\,C^T-I$ has the magnitude ${power(np.abs(C @ C.T - np.eye(3)).max())}$, and $\det C={np.linalg.det(C):.12f}$. "
          "The determinant of an orthogonal matrix is $+1$ or $-1$; the value $+1$ corresponds to right-handed axes and $-1$ to a set in which one axis is reflected "
          "(Schaub and Junkins, eq. (3.14) and p. 66).")


def _squares(v, d):
    return "+".join(rf"{_paren(number(q, d))}^2" for q in v)


def _one_rotation(T, C):
    axis, angle = R.axis_angle(C)
    q = R.quaternion(C)
    T.head("The equivalent single rotation: Euler axis, angle and quaternion")
    T.par(r"By Euler's principal rotation theorem, any orientation of a frame is reached from any other by a single rotation through an angle $\Phi$ about an axis $\hat{\mathbf{e}}$ that is "
          r"fixed in both (Schaub and Junkins, Theorem 3.1, p. 78). A sequence of rotations is therefore equivalent to one rotation. In axes whose third unit vector is $\hat{\mathbf{e}}$, the "
          r"matrix is $R_3(\Phi)$, and its trace, the sum of the diagonal elements, is $\cos\Phi+\cos\Phi+1$. The trace is invariant under a change of axes, because "
          r"$\mathrm{trace}(S\,C\,S^T)=\mathrm{trace}(C\,S^TS)=\mathrm{trace}\,C$ for any rotation matrix $S$. The angle $0\leq\Phi\leq180^\circ$ follows from (Schaub and Junkins, eq. (3.72))")
    tr = float(np.trace(C))
    T.lines([r"\mathrm{trace}\,C&=1+2\,\cos\Phi",
             rf"\cos\Phi&=\frac{{\mathrm{{trace}}\,C-1}}{{2}}=\frac{{{add(*np.diag(C))}-1}}{{2}}={number((tr - 1) / 2)}",
             rf"\Phi&={number(np.degrees(angle), 4)}^\circ"])
    s = np.sin(angle)
    if s > 1e-6:
        T.par(r"The axis follows from the differences of the off-diagonal elements. For $R_3(\Phi)$ the only non-zero difference is $C_{12}-C_{21}=\sin\Phi-(-\sin\Phi)=2\,\sin\Phi$, which "
              r"belongs to the third axis. In arbitrary axes (Schaub and Junkins, eq. (3.73)),")
        d = [C[1, 2] - C[2, 1], C[2, 0] - C[0, 2], C[0, 1] - C[1, 0]]
        T.eq(r"\hat{\mathbf{e}}=\frac{1}{2\,\sin\Phi}\begin{bmatrix}C_{23}-C_{32}\\C_{31}-C_{13}\\C_{12}-C_{21}\end{bmatrix}"
             rf"=\frac{{1}}{{2\cdot{number(s)}}}{numbers(d)}={numbers(axis)}")
        T.par(r"The axis is invariant under the rotation, $C\,\hat{\mathbf{e}}=\hat{\mathbf{e}}$, and therefore has the same components in the old and in the new axes "
              "(Schaub and Junkins, eq. (3.60)).")
    else:
        T.par(r"For the present matrix $\sin\Phi=0$" + (". The matrix is the identity, and the axis is undefined." if angle < 1 else
                                     rf". The matrix is then $2\,\hat{{\mathbf{{e}}}}\,\hat{{\mathbf{{e}}}}^T-I$ (Schaub and Junkins, eq. (3.71) with $\Phi=180^\circ$). Its diagonal yields the squares of the components of $\hat{{\mathbf{{e}}}}$, and the remaining elements yield their relative signs: $\hat{{\mathbf{{e}}}}=({listed(axis)})$."))
    T.par(r"The unit quaternion represents the same rotation by four numbers (Curtis, eq. (9.146), where the scalar part is the fourth element). Here the scalar part is placed first:")
    T.eq(rf"q=\begin{{bmatrix}}\cos(\Phi/2)\\\hat{{\mathbf{{e}}}}\,\sin(\Phi/2)\end{{bmatrix}}=\begin{{bmatrix}}{number(np.cos(angle / 2))}\\"
         + r"\\".join(rf"{_paren(number(e))}\cdot{number(np.sin(angle / 2))}" for e in axis) + rf"\end{{bmatrix}}={numbers(q)}")


# ------------------------------------------------------------------ one change of axes
def lesson_html(case, sequence, angles, vector, velocity, theme):
    """The whole derivation for the numbers on the page."""
    T = Text(theme)
    vector, velocity = np.asarray(vector, float), np.asarray(velocity, float)
    n = len(sequence.turns)
    T.title(case.title)
    T.par(case.question)
    T.par(f"The old axes are <b>{case.names[0]}</b>, and the new axes are <b>{case.names[1]}</b>. The vector remains fixed in space, and its components are expressed in the rotated axes.")
    at = len(T.out)
    _idea(T)
    r0, v0 = vector, velocity
    if case.key == "em_se":
        r0, v0 = _circular_before(T, vector, velocity)
    unit = {"LU": "km"}.get(case.unit, case.unit)
    if n > 1:
        T.par(rf"The matrix is the product of {('', '', 'two', 'three')[n]} elementary rotations, which are numbered by an index: $\mathbf{{r}}_0$ denotes the old components and "
              rf"$\mathbf{{r}}_{{{n}}}$ the new ones.")
    T.par(rf"The vector given on this page is $\mathbf{{r}}_0=({listed(r0, digits_for(r0))})$" + (rf"$\ \mathrm{{{unit}}}$." if unit else "."))
    r, seen = r0, {}
    for k, (turn, a) in enumerate(zip(sequence.turns, angles)):
        T.head(f"Rotation {k + 1}: ${turn.tex()}$" if n > 1 else f"The elementary rotation ${turn.tex()}$")
        r = _turn(T, k, turn, float(a), r, seen)
    C = sequence.matrix(angles)
    if n > 1:
        _product(T, sequence, angles, r0)
    if case.key == "enu" and np.linalg.norm(r) > 0:
        _antenna(T, r)
    T.out[at:at] = _short(theme, sequence, C, case.rate, r0, v0, r, unit)
    if case.rate is not None:
        v = _velocity(T, C, case.rate, r0, v0, r, r"\mathbf{r}_0", r"\mathbf{r}_1", sequence.turns[0], float(angles[0]))
        if case.key == "rotating":
            _circular_after(T, r, v)
        elif case.key == "em_se":
            _second_frame(T, r, v, float(angles[0]))
        _six(T, C, case.rate)
    _back(T, C, r0, r, n, case.rate is not None)
    _one_rotation(T, C)
    if case.key == "euler":
        _lock(T, sequence, angles)
    if case.note:
        T.head("Remarks")
        T.par(case.note)
    T.head("Sources")
    T.par(sources(case.key))
    return T.html()


def _short(theme, sequence, C, rate, r0, v0, r, unit):
    """The result before its derivation."""
    T, n = Text(theme), len(sequence.turns)
    T.par("The new components follow from the old ones by multiplication with one matrix. Its rows are the new unit vectors, expressed in the old axes:")
    T.eq(rf"\mathbf{{r}}_{{{n}}}=C\,\mathbf{{r}}_0\,,\qquad C={sequence.product_tex()}")
    T.eq(rf"C={R.matrix_tex([[R.tex(p) for p in row] for row in sequence.expressions()])}")
    d = digits_for(r0, r)
    T.par("For the angles and the vector entered on the left, this gives")
    T.eq(rf"\mathbf{{r}}_{{{n}}}={numbers(C)}{numbers(r0, d)}={numbers(r, d)}" + (rf"\ \mathrm{{{unit}}}" if unit else ""))
    if rate is not None:
        T.par("The new axes rotate, and the velocity relative to them contains an additional term, which is derived below:")
        T.eq(rf"\dot{{\mathbf{{r}}}}_1=C\,\dot{{\mathbf{{r}}}}_0-\omega\times\mathbf{{r}}_1={numbers(C @ v0 - np.cross([0, 0, rate], r))}\ \mathrm{{km/s}}")
    return T.out


def _antenna(T, r):
    n = float(np.linalg.norm(r))
    T.head("Elevation and azimuth of the line of sight", False)
    T.par(r"The elevation is the angle between the line of sight and the local horizontal plane spanned by $E$ and $N$. Its sine is the ratio of $U$ to the distance $|\mathbf{r}|$. "
          "The azimuth is measured in the horizontal plane from north, positive towards east (Curtis, eq. (5.58), p. 268):")
    T.lines([rf"\sin(\mathrm{{elevation}})&=\frac{{U}}{{|\mathbf{{r}}|}}=\frac{{{number(r[2], 3)}}}{{{number(n, 3)}}}={number(r[2] / n)}\quad\Rightarrow\quad"
             rf"\mathrm{{elevation}}={number(np.degrees(np.arcsin(r[2] / n)), 3)}^\circ",
             rf"\tan(\mathrm{{azimuth}})&=\frac{{E}}{{N}}=\frac{{{number(r[0], 3)}}}{{{number(r[1], 3)}}}\quad\Rightarrow\quad"
             rf"\mathrm{{azimuth}}={number(np.degrees(np.arctan2(r[0], r[1])) % 360, 3)}^\circ"])
    T.par("The quadrant of the azimuth follows from the signs of $E$ and $N$, which the function atan2 evaluates separately.")


def _lock(T, sequence, angles):
    a, b, c = (t.axis for t in sequence.turns)
    same = a == c
    near = abs(np.sin(angles[1])) if same else abs(np.cos(angles[1]))
    T.head("The singularity of the sequence (gimbal lock)")
    if same:
        T.par(rf"For $\beta=0$ the second rotation is the identity, $R_{b}(0)=I$. The first and the third rotation then act about the same axis, and their angles add:")
        T.eq(rf"C=R_{c}(\gamma)\,I\,R_{a}(\alpha)=R_{a}(\alpha+\gamma)")
        T.par(r"The matrix depends only on the sum $\alpha+\gamma$, and every pair of angles with the same sum describes the same orientation. For $\beta=180^\circ$ the matrix depends only on "
              "the difference of the two angles (Schaub and Junkins, Section 3.2, pp. 77–78).")
    else:
        T.par(rf"For $\beta=\pm90^\circ$ the second rotation aligns the axis of the first rotation with that of the third. The first and the third angle are then measured in the same plane, and the "
              r"matrix depends only on the sum or the difference of $\alpha$ and $\gamma$ (Schaub and Junkins, Section 3.2, pp. 77–78).")
    f = r"\sin" if same else r"\cos"
    T.par((rf"<b>The present angles are singular</b>, ${f}\beta=0$." if near < 1e-3 else
           rf"For the present angles $|{f}\beta|={near:.4f}$. As this value approaches zero, a small change of orientation requires an increasingly large change of $\alpha$ and $\gamma$.")
          + " This condition is known as gimbal lock.")


# ------------------------------------------------------------------ circular orbits
def _circular():
    from .. import synodic
    return synodic.circular()


def _mu_em():
    from ..models import CR3BP
    return CR3BP.system("earth-moon").mu


def _circular_after(T, r, v):
    """From Earth-centred turning axes to the units of the three-body problem."""
    k, mu = _circular(), _mu_em()
    L, n = k.l1, 1 / k.t1
    q = r - [mu * L, 0, 0]
    x, xp = q / L, v / (n * L)
    T.head("Translation of the origin from the Earth to the barycentre")
    T.par(r"The origin of the synodic frame is the barycentre $\mathbf{b}$ of the Earth and the Moon, whose masses are $m_1$ and $m_2$ and whose positions are $\mathbf{r}_E$ and "
          r"$\mathbf{r}_M$. It is defined by $m_1(\mathbf{r}_E-\mathbf{b})+m_2(\mathbf{r}_M-\mathbf{b})=0$, and solving for $\mathbf{b}$ gives")
    T.eq(r"(m_1+m_2)\,\mathbf{b}=m_1\,\mathbf{r}_E+m_2\,\mathbf{r}_M\quad\Rightarrow\quad\mathbf{b}=\frac{m_1\,\mathbf{r}_E+m_2\,\mathbf{r}_M}{m_1+m_2}")
    T.par(r"The Earth is the origin of the axes used so far, $\mathbf{r}_E=0$, and in the rotated axes the Moon lies on the $x$-axis at $\mathbf{r}_M=(L,0,0)$, where $L$ is the constant "
          r"distance of the two bodies. With the mass ratio $\mu$, the barycentre and the position $\mathbf{q}$ relative to it are")
    T.eq(rf"\mu=\frac{{m_2}}{{m_1+m_2}}={number(mu, 9)}\,,\qquad\mathbf{{b}}=\begin{{bmatrix}}\mu\,L\\0\\0\end{{bmatrix}}=\begin{{bmatrix}}{number(mu, 9)}\cdot{number(L, 3)}\\0\\0\end{{bmatrix}}"
         rf"={numbers([mu * L, 0, 0], 3)}\ \mathrm{{km}}")
    T.eq(rf"\mathbf{{q}}=\mathbf{{r}}_1-\mathbf{{b}}={numbers(r, 3)}-{numbers([mu * L, 0, 0], 3)}={numbers(q, 3)}\ \mathrm{{km}}")
    T.par(r"The barycentre is at rest in the rotating axes, $\dot{\mathbf{b}}=0$, and the translation therefore leaves the velocity unchanged, $\dot{\mathbf{q}}=\dot{\mathbf{r}}_1$.")
    T.head("Units of the circular restricted three-body problem", False)
    T.par(rf"The unit of length is the distance of the primaries, $\mathrm{{LU}}=L={number(L, 3)}$ km. The unit of time is $\mathrm{{TU}}=1/n={number(1 / n, 3)}$ s, where $n$ is the mean "
          r"motion; in this time the frame rotates through one radian. The nondimensional position is")
    T.eq(rf"\xi=\frac{{\mathbf{{q}}}}{{L}}=\frac{{1}}{{{number(L, 3)}}}{numbers(q, 3)}={numbers(x, 9)}\ \mathrm{{LU}}")
    T.par(r"With the nondimensional time $\tau=n\,t$, the chain rule gives $\frac{d}{d\tau}=\frac{dt}{d\tau}\frac{d}{dt}=\frac{1}{n}\frac{d}{dt}$. The nondimensional velocity is therefore")
    T.eq(rf"\xi'=\frac{{d\xi}}{{d\tau}}=\frac{{1}}{{n}}\,\frac{{\dot{{\mathbf{{q}}}}}}{{L}}=\frac{{\dot{{\mathbf{{q}}}}}}{{n\,L}}\,,\qquad n\,L=\frac{{{number(L, 3)}}}{{{number(1 / n, 3)}}}={number(n * L, 9)}\ \mathrm{{km/s}}")
    T.eq(rf"\xi'=\frac{{1}}{{{number(n * L, 9)}}}{numbers(v)}={numbers(xp, 9)}\ \mathrm{{LU/TU}}")
    T.par("These six numbers are a state in the units of the page Periodic orbits. Combining all steps gives the complete transformation:")
    T.eq(r"\xi=\frac{C\,\mathbf{r}_0}{L}-\begin{bmatrix}\mu\\0\\0\end{bmatrix}\,,\qquad\xi'=\frac{C\,\dot{\mathbf{r}}_0-\omega\times C\,\mathbf{r}_0}{n\,L}")
    T.head("Verification: the Earth and the Moon are at rest")
    T.par(r"For the Earth, $\mathbf{r}_0=0$ and $\dot{\mathbf{r}}_0=0$, so that $\xi=(-\mu,0,0)$ and $\xi'=0$. The Moon moves on a circle of radius $L$, for which")
    T.lines([r"\mathbf{r}_0&=L\,(\cos\theta,\ \sin\theta,\ 0)\quad\Rightarrow\quad C\,\mathbf{r}_0=(L\,\cos^2\theta+L\,\sin^2\theta,\ {-L\,\sin\theta\,\cos\theta}+L\,\cos\theta\,\sin\theta,\ 0)=(L,0,0)",
             r"\dot{\mathbf{r}}_0&=n\,L\,(-\sin\theta,\ \cos\theta,\ 0)\quad\Rightarrow\quad C\,\dot{\mathbf{r}}_0=(0,\ n\,L,\ 0)\,,\qquad\omega\times C\,\mathbf{r}_0=(0,\ n\,L,\ 0)"])
    T.par(r"The two contributions to the velocity cancel, and the state of the Moon is $\xi=(1-\mu,0,0)$ and $\xi'=0$. Both primaries are at rest in the synodic frame.")


def _circular_before(T, x, xp):
    """From the units of the Earth–Moon problem to km and km/s."""
    k = _circular()
    T.head("Definition of the two synodic frames")
    T.par("Both frames are synodic frames of a circular restricted three-body problem (CR3BP). They differ in the origin, in the direction of the axes, in the rate of rotation and in "
          "the units of length and time:")
    T.lines([rf"L_\mathrm{{EM}}&={number(k.l1, 3)}\ \mathrm{{km}}\,,\qquad T_\mathrm{{EM}}=1/n_\mathrm{{EM}}={number(k.t1, 3)}\ \mathrm{{s}}",
             rf"L_\mathrm{{SE}}&={number(k.l2, 3)}\ \mathrm{{km}}\,,\qquad T_\mathrm{{SE}}=1/n_\mathrm{{SE}}={number(k.t2, 3)}\ \mathrm{{s}}\,,\qquad\mu_\mathrm{{SE}}={power(k.mu2, 9)}"])
    T.par(r"The two problems share the barycentre $B$ of the Earth and the Moon. It is the origin of the Earth–Moon frame and the smaller primary of the Sun–Earth frame, located there at "
          r"$X=1-\mu_\mathrm{SE}$. All position vectors below are measured from $B$ until the last step.")
    T.head("Dimensional position and velocity in the Earth–Moon frame")
    T.par(r"The nondimensional position $\xi$ is converted to kilometres by multiplication with $L_\mathrm{EM}$. The nondimensional velocity is $\xi'=d\xi/d\tau$ with $\tau=t/T_\mathrm{EM}$, "
          "so that")
    T.eq(r"\mathbf{r}_0=L_\mathrm{EM}\,\xi\,,\qquad\dot{\mathbf{r}}_0=L_\mathrm{EM}\,\frac{d\xi}{d\tau}\,\frac{d\tau}{dt}=\frac{L_\mathrm{EM}}{T_\mathrm{EM}}\,\xi'")
    r, s = k.l1 * x, k.l1 / k.t1
    T.eq(rf"\mathbf{{r}}_0={number(k.l1, 3)}\cdot{numbers(x, 9)}={numbers(r, 3)}\ \mathrm{{km}}")
    T.eq(rf"\dot{{\mathbf{{r}}}}_0=\frac{{{number(k.l1, 3)}}}{{{number(k.t1, 3)}}}\cdot{numbers(xp, 9)}={number(s, 9)}\cdot{numbers(xp, 9)}={numbers(s * xp)}\ \mathrm{{km/s}}")
    T.head("The angle between the two frames")
    T.par(r"Let $\theta$ be the angle from the $X$-axis of the Sun–Earth frame, which points away from the Sun, to the $x$-axis of the Earth–Moon frame, which points from the Earth to the "
          r"Moon. The value $\theta=0$ corresponds to full Moon and $\theta=180^\circ$ to new Moon (Boudad, p. 39). Relative to inertial axes, the two frames rotate at the rates "
          r"$n_\mathrm{EM}$ and $n_\mathrm{SE}$, so that")
    rate = 1 / k.t1 - 1 / k.t2
    T.eq(rf"\dot{{\theta}}=n_\mathrm{{EM}}-n_\mathrm{{SE}}=\frac{{1}}{{{number(k.t1, 3)}}}-\frac{{1}}{{{number(k.t2, 3)}}}={power(rate, 9)}\ \mathrm{{rad/s}}")
    T.par(rf"One revolution of $\theta$ takes $2\pi/\dot{{\theta}}={number(2 * np.pi / rate / 86400, 2)}$ days, which is the synodic month of this model. The mean synodic month of the Moon is "
          rf"29.53 days (Wakker, p. 257). The difference arises because Kepler's third law with $L_\mathrm{{EM}}$ and the masses of the model gives a sidereal period of "
          rf"{number(2 * np.pi * k.t1 / 86400, 2)} days, compared with 27.322 days for the Moon (Curtis, Table A.1). The transformation from the Earth–Moon to the Sun–Earth frame rotates the "
          r"axes back by $\theta$, that is, by the angle $-\theta$.")
    return r, s * xp


def _second_frame(T, r, v, theta):
    k = _circular()
    X, Xp = r / k.l2 + [1 - k.mu2, 0, 0], v * k.t2 / k.l2
    T.head("Origin and units of the Sun–Earth frame", False)
    T.par(r"The position is divided by the unit of length $L_\mathrm{SE}$, and the position of $B$ on the $X$-axis is added:")
    T.eq(rf"\mathbf{{X}}=\frac{{\mathbf{{r}}_1}}{{L_\mathrm{{SE}}}}+\begin{{bmatrix}}1-\mu_\mathrm{{SE}}\\0\\0\end{{bmatrix}}={numbers(r / k.l2, 9)}+{numbers([1 - k.mu2, 0, 0], 9)}={numbers(X, 9)}\ \mathrm{{LU_{{SE}}}}")
    T.par(r"The point $B$ is at rest in the Sun–Earth frame, and the translation does not contribute to the velocity. With the nondimensional time $\tau_\mathrm{SE}=t/T_\mathrm{SE}$,")
    T.eq(rf"\mathbf{{X}}'=\frac{{T_\mathrm{{SE}}}}{{L_\mathrm{{SE}}}}\,\dot{{\mathbf{{r}}}}_1=\frac{{{number(k.t2, 3)}}}{{{number(k.l2, 3)}}}\cdot{numbers(v)}={numbers(Xp, 9)}\ \mathrm{{LU_{{SE}}/TU_{{SE}}}}")
    T.head("The complete transformation and its inverse")
    T.par(r"The relations $\mathbf{r}_0=L_\mathrm{EM}\,\xi$, $\dot{\mathbf{r}}_0=(L_\mathrm{EM}/T_\mathrm{EM})\,\xi'$ and $\omega=-(n_\mathrm{EM}-n_\mathrm{SE})\,\hat{\mathbf{z}}$ are substituted "
          "into the results above. With the ratios of the units")
    T.eq(rf"k=\frac{{L_\mathrm{{EM}}}}{{L_\mathrm{{SE}}}}={number(k.k, 9)}\,,\qquad g=\frac{{T_\mathrm{{SE}}}}{{T_\mathrm{{EM}}}}={number(k.g, 9)}")
    T.par(r"and the identity $(n_\mathrm{EM}-n_\mathrm{SE})\,T_\mathrm{SE}=T_\mathrm{SE}/T_\mathrm{EM}-1=g-1$, this yields")
    T.lines([r"\mathbf{X}&=k\,R_3(-\theta)\,\xi+(1-\mu_\mathrm{SE},\,0,\,0)",
             r"\mathbf{X}'&=k\left[g\,R_3(-\theta)\,\xi'+(g-1)\,\hat{\mathbf{z}}\times R_3(-\theta)\,\xi\right]"])
    T.par("Solving these equations for the Earth–Moon state gives the inverse transformation, from the Sun–Earth to the Earth–Moon frame:")
    T.lines([r"\mathbf{p}&=\frac{1}{k}\left[\mathbf{X}-(1-\mu_\mathrm{SE},\,0,\,0)\right]\,,\qquad\xi=R_3(\theta)\,\mathbf{p}",
             r"\xi'&=\frac{1}{g}\,R_3(\theta)\left[\frac{1}{k}\,\mathbf{X}'-(g-1)\,\hat{\mathbf{z}}\times\mathbf{p}\right]"])
    back = k.back(np.r_[X, Xp], theta)
    T.par(rf"For the numbers above, the inverse transformation yields $\xi=({listed(back[:3], 6)})$ and $\xi'=({listed(back[3:], 6)})$, which is the initial state of this page.")


# ------------------------------------------------------------------ synodic and inertial frames, on a date
class _Names(dict):
    def __missing__(self, body):
        return body.replace("_BARYCENTER", "").replace("_", " ").title()


BODY = _Names({"SUN": "the Sun", "EARTH": "the Earth", "MOON": "the Moon", "EARTH_BARYCENTER": "the barycentre of the Earth and the Moon",
        "MARS_BARYCENTER": "Mars", "JUPITER_BARYCENTER": "Jupiter"})


def _sub(symbol, tag):
    return rf"{symbol}_{{\mathrm{{{tag}}}}}" if tag else symbol


def _axes(T, f, a, axes, tag, again):
    """The axes of a synodic frame and their rates from R, V and A. With `again` the formulas are known and only numbers follow."""
    p1, p2 = (BODY[q] for q in f.pair)
    s = lambda q: _sub(q, tag)  # noqa: E731
    RR, VV, AA, L, h = s(r"\mathbf{R}"), s(r"\mathbf{V}"), s(r"\mathbf{A}"), s("L"), s("h")
    x, y, z = (s(q) for q in HAT)
    e = int(np.floor(np.log10(np.abs(a.A).max())))
    first = T.head(f"The axes of the frame {f.name}")
    T.par(rf"The ephemeris JPL DE440 provides the position ${RR}$ and the velocity ${VV}$ of {p2} relative to {p1}, in {axes} axes. The acceleration ${AA}$ is the central difference of the "
          rf"velocity: the values one minute before and one minute after the epoch are subtracted and divided by 120&nbsp;s.")
    T.eq(rf"{RR}={numbers(a.R, 3)}\ \mathrm{{km}}\,,\quad {VV}={numbers(a.V, 9)}\ \frac{{\mathrm{{km}}}}{{\mathrm{{s}}}}\,,\quad {AA}={numbers(a.A / 10.0**e, 6)}\ 10^{{{e}}}\,\frac{{\mathrm{{km}}}}{{\mathrm{{s}}^2}}")
    if again:
        T.par(rf"The axes are defined as for the first frame: $\hat{{\mathbf{{x}}}}$ points from {p1} to {p2}, $\hat{{\mathbf{{z}}}}$ is parallel to $\mathbf{{R}}\times\mathbf{{V}}$ and $\hat{{\mathbf{{y}}}}=\hat{{\mathbf{{z}}}}\times\hat{{\mathbf{{x}}}}$.")
    else:
        T.par(rf"<b>The x-axis</b> points from {p1} to {p2}. Its unit vector is the relative position divided by the instantaneous distance (Pavlak, eq. (2.53)):")
    T.eq(rf"{L}=|{RR}|=\sqrt{{{_squares(a.R, 3)}}}={number(a.L, 3)}\ \mathrm{{km}}\,,\qquad {x}=\frac{{{RR}}}{{{L}}}={numbers(a.C[0], 9)}")
    if not again:
        T.par(r"<b>The z-axis</b> is normal to the instantaneous plane of the relative motion. It is parallel to the specific angular momentum $\mathbf{h}$, the cross product of the relative "
              "position and velocity (Pavlak, eq. (2.54)):")
        T.eq(rf"\mathbf{{h}}={RR}\times{VV}=\begin{{bmatrix}}R_yV_z-R_zV_y\\R_zV_x-R_xV_z\\R_xV_y-R_yV_x\end{{bmatrix}}={numbers(a.h_vec, 3)}\ \frac{{\mathrm{{km}}^2}}{{\mathrm{{s}}}}")
        T.eq(rf"{h}=|\mathbf{{h}}|={number(a.h, 3)}\ \frac{{\mathrm{{km}}^2}}{{\mathrm{{s}}}}\,,\qquad {z}=\frac{{\mathbf{{h}}}}{{{h}}}={numbers(a.C[2], 9)}")
        T.par("<b>The y-axis</b> completes the right-handed set (Pavlak, eq. (2.55)). It lies in the instantaneous plane of the relative motion, on the side towards which "
              f"{p2} moves:")
        T.eq(rf"{y}={z}\times{x}=\begin{{bmatrix}}z_y\,x_z-z_z\,x_y\\z_z\,x_x-z_x\,x_z\\z_x\,x_y-z_y\,x_x\end{{bmatrix}}={numbers(a.C[1], 9)}")
        T.par("The component of a vector along a new axis is the scalar product with its unit vector. The three unit vectors therefore form the rows of the direction cosine matrix:")
    else:
        T.eq(rf"\mathbf{{h}}={RR}\times{VV}={numbers(a.h_vec, 3)}\,,\quad {h}={number(a.h, 3)}\ \frac{{\mathrm{{km}}^2}}{{\mathrm{{s}}}}\,,\quad {z}={numbers(a.C[2], 9)}\,,\quad {y}={numbers(a.C[1], 9)}")
    T.eq(rf"{s('C')}=\begin{{bmatrix}}{x}^T\\{y}^T\\{z}^T\end{{bmatrix}}={numbers(a.C, 9)}")
    days = 2 * np.pi / a.omega[2] / 86400
    Az = float(a.A @ a.C[2])
    if not again:
        second = T.head("Rate of change of the distance and angular velocity of the axes")
        T.par(rf"<b>The distance.</b> Differentiating ${L}^2={RR}\cdot{RR}$ with respect to time gives $2{L}\dot{{L}}=2\,{RR}\cdot{VV}$, and division by $2{L}$ yields")
        T.eq(rf"\dot{{L}}=\frac{{{RR}\cdot{VV}}}{{{L}}}={x}\cdot{VV}={dot(a.C[0], a.V, 6, 6)}={number(a.Ldot, 9)}\ \mathrm{{km/s}}")
        T.par(rf"<b>The x-axis.</b> By the product rule, $\mathbf{{R}}=L\,\hat{{\mathbf{{x}}}}$ gives $\mathbf{{V}}=\dot{{L}}\,\hat{{\mathbf{{x}}}}+L\,\dot{{\hat{{\mathbf{{x}}}}}}$. Because the length of a unit vector is constant, "
              r"$\hat{\mathbf{x}}\cdot\hat{\mathbf{x}}=1$ implies $\hat{\mathbf{x}}\cdot\dot{\hat{\mathbf{x}}}=0$. The velocity $\mathbf{V}$ is perpendicular to $\hat{\mathbf{z}}$, so that "
              r"$\dot{\hat{\mathbf{x}}}$ has no component along $\hat{\mathbf{z}}$ either. The only remaining component is parallel to $\hat{\mathbf{y}}$ and is denoted by $\omega_z$. Substitution into "
              r"$\mathbf{h}$, with $\hat{\mathbf{x}}\times\hat{\mathbf{x}}=0$ and $\hat{\mathbf{x}}\times\hat{\mathbf{y}}=\hat{\mathbf{z}}$, yields")
        T.lines([r"\dot{\hat{\mathbf{x}}}&=\omega_z\,\hat{\mathbf{y}}",
                 r"\mathbf{h}&=\mathbf{R}\times\mathbf{V}=L\,\hat{\mathbf{x}}\times(\dot{L}\,\hat{\mathbf{x}}+L\,\omega_z\,\hat{\mathbf{y}})=L^2\,\omega_z\,\hat{\mathbf{z}}\quad\Rightarrow\quad\omega_z=\frac{h}{L^2}"])
        T.par(r"<b>The z-axis.</b> The direction of $\hat{\mathbf{z}}$ changes when the instantaneous plane of the relative motion changes its orientation. Let $A_x$, $A_y$ and $A_z$ be the components of "
              r"$\mathbf{A}$ along the synodic axes. In the derivative of $\mathbf{h}$ the first product vanishes, because $\mathbf{V}\times\mathbf{V}=0$:")
        T.eq(r"\dot{\mathbf{h}}=\mathbf{V}\times\mathbf{V}+\mathbf{R}\times\mathbf{A}=L\,\hat{\mathbf{x}}\times(A_x\hat{\mathbf{x}}+A_y\hat{\mathbf{y}}+A_z\hat{\mathbf{z}})=L\,A_y\,\hat{\mathbf{z}}-L\,A_z\,\hat{\mathbf{y}}")
        T.par(r"Differentiating $\mathbf{h}=h\,\hat{\mathbf{z}}$ gives $\dot{h}\,\hat{\mathbf{z}}+h\,\dot{\hat{\mathbf{z}}}$ for the same derivative. The component along $\hat{\mathbf{z}}$ is the rate of change of "
              r"the magnitude $h$, and the component along $\hat{\mathbf{y}}$ determines the rotation of the axis:")
        T.eq(r"\dot{\hat{\mathbf{z}}}=-\frac{L\,A_z}{h}\,\hat{\mathbf{y}}")
        T.par(r"<b>The angular velocity.</b> A unit vector $\hat{\mathbf{e}}$ fixed in axes that rotate with the angular velocity $\omega=\omega_x\hat{\mathbf{x}}+\omega_y\hat{\mathbf{y}}+\omega_z\hat{\mathbf{z}}$ has the "
              r"derivative $\omega\times\hat{\mathbf{e}}$ (Schaub and Junkins, eq. (3.22)). Comparison with the two results above determines the three components:")
        T.lines([r"\omega\times\hat{\mathbf{x}}&=\omega_z\,\hat{\mathbf{y}}-\omega_y\,\hat{\mathbf{z}}=\frac{h}{L^2}\,\hat{\mathbf{y}}\quad\Rightarrow\quad\omega_z=\frac{h}{L^2}\,,\ \ \omega_y=0",
                 r"\omega\times\hat{\mathbf{z}}&=\omega_y\,\hat{\mathbf{x}}-\omega_x\,\hat{\mathbf{y}}=-\frac{L\,A_z}{h}\,\hat{\mathbf{y}}\quad\Rightarrow\quad\omega_x=\frac{L\,A_z}{h}"])
        T.par("The numerical values are")
    else:
        second = first
        T.par(r"The rate of change of the distance and the angular velocity follow from the equations derived for the first frame:")
        T.eq(rf"\dot{{L}}={x}\cdot{VV}={dot(a.C[0], a.V, 6, 6)}={number(a.Ldot, 9)}\ \mathrm{{km/s}}")
    T.lines([rf"\omega_z&=\frac{{{number(a.h, 3)}}}{{({number(a.L, 3)})^2}}={power(a.omega[2], 9)}\ \mathrm{{rad/s}}",
             rf"A_z&={AA}\cdot{z}={power(Az, 6)}\ \mathrm{{km/s^2}}",
             rf"\omega_x&=\frac{{{number(a.L, 3)}\cdot{_paren(power(Az, 6))}}}{{{number(a.h, 3)}}}={power(a.omega[0], 6)}\ \mathrm{{rad/s}}"])
    T.par(rf"At this rate, one revolution of the axes takes ${number(days, 2)}$ days. The component $\omega_x$ describes the rotation of the instantaneous plane of the relative motion about the "
          r"$x$-axis; "
          + (r"it is zero to all digits shown." if abs(a.omega[0]) < 1e-14 * a.omega[2] else rf"its magnitude is ${power(abs(a.omega[0] / a.omega[2]))}$ of $\omega_z$.")
          + ("" if again else r" In the CR3BP, $\omega_x=0$ and $\dot{L}=0$, and $\omega_z$ is constant."))
    if not again:
        T.par(r"<b>The derivative of the matrix.</b> The rows of $C$ are the unit vectors, and the rows of $\dot{C}$ are therefore their time derivatives. With "
              r"$\dot{\hat{\mathbf{y}}}=\omega\times\hat{\mathbf{y}}=\omega_x\hat{\mathbf{z}}-\omega_z\hat{\mathbf{x}}$, the matrix satisfies (Schaub and Junkins, eq. (3.27))")
        T.eq(r"\dot{C}=\begin{bmatrix}\omega_z\,\hat{\mathbf{y}}^T\\\omega_x\,\hat{\mathbf{z}}^T-\omega_z\,\hat{\mathbf{x}}^T\\-\omega_x\,\hat{\mathbf{y}}^T\end{bmatrix}"
             r"=\begin{bmatrix}0&\omega_z&0\\-\omega_z&0&\omega_x\\0&-\omega_x&0\end{bmatrix}C=-[\omega]_\times C")
    return first, second


def _mass_ratio(T, f, a, tag):
    from .. import spice
    g1, g2 = (spice.gm(q) for q in f.pair)
    T.eq(rf"{_sub(chr(92) + 'mu', tag)}=\frac{{GM_2}}{{GM_1+GM_2}}=\frac{{{number(g2, 3)}}}{{{number(g1, 3)}+{number(g2, 3)}}}={number(a.mu, 12)}")


def _barycentre(T, f, a, first, centre, tag, sign, r, v, new_r, new_v, letter):
    """Between the centre of the inertial axes and the barycentre of the pair. sign = -1: into the synodic frame."""
    p1, p2 = (BODY[q] for q in f.pair)
    mu, RR, VV = _sub(r"\mu", tag), _sub(r"\mathbf{R}", tag), _sub(r"\mathbf{V}", tag)
    T.par(rf"The origin of the synodic frame is the barycentre $\mathbf{{b}}$ of the two bodies, which have the masses $m_1$ and $m_2$ and the positions $\mathbf{{r}}_1$ and $\mathbf{{r}}_2$. It is defined by "
          rf"$m_1(\mathbf{{r}}_1-\mathbf{{b}})+m_2(\mathbf{{r}}_2-\mathbf{{b}})=0$. Solving for $\mathbf{{b}}$ and substituting $\mathbf{{r}}_2=\mathbf{{r}}_1+{RR}$ gives")
    T.eq(rf"\mathbf{{b}}=\frac{{m_1\mathbf{{r}}_1+m_2\mathbf{{r}}_2}}{{m_1+m_2}}=\mathbf{{r}}_1+\frac{{m_2}}{{m_1+m_2}}\,{RR}=\mathbf{{r}}_1+{mu}\,{RR}\,,\qquad\dot{{\mathbf{{b}}}}=\dot{{\mathbf{{r}}}}_1+{mu}\,{VV}")
    _mass_ratio(T, f, a, tag)
    at_centre = not np.any(first)
    T.par(rf"In the present case $\mathbf{{r}}_1=0$, because {p1} is the origin of the inertial axes." if at_centre else
          rf"The state of {p1} relative to {BODY[centre]}, $\mathbf{{r}}_1$ and $\dot{{\mathbf{{r}}}}_1$, is also taken from the ephemeris.")
    mR, mV = a.mu * a.R, a.mu * a.V
    rho, rhod = _sub(r"\rho", tag), _sub(r"\dot{\rho}", tag)
    if sign < 0:
        T.par("The position and the velocity relative to the barycentre are, component by component,")
        T.lines([rf"{rho}&=\mathbf{{r}}-\mathbf{{r}}_1-{mu}\,{RR}"] + [rf"{rho.replace('rho', 'rho')}\,[{q}]&={add(r[j], *([] if at_centre else [-first[j]]), -mR[j], digits=3)}={number(new_r[j], 3)}\ \mathrm{{km}}"
                                                                    for j, q in enumerate(XYZ)])
        T.lines([rf"{rhod}&=\dot{{\mathbf{{r}}}}-\dot{{\mathbf{{r}}}}_1-{mu}\,{VV}"] + [rf"{rhod}\,[{q}]&={add(v[j], *([] if at_centre else [-first[3 + j]]), -mV[j], digits=9)}={number(new_v[j], 9)}\ \mathrm{{km/s}}"
                                                                                      for j, q in enumerate(XYZ)])
    else:
        T.par(f"The state of the barycentre is added to obtain the position and the velocity relative to {BODY[centre]}, component by component:")
        T.lines([rf"\mathbf{{r}}&={rho}+{mu}\,{RR}+\mathbf{{r}}_1"] + [rf"\mathbf{{r}}\,[{q}]&={add(r[j], mR[j], *([] if at_centre else [first[j]]), digits=3)}={number(new_r[j], 3)}\ \mathrm{{km}}"
                                                                     for j, q in enumerate(XYZ)])
        T.lines([rf"\dot{{\mathbf{{r}}}}&={rhod}+{mu}\,{VV}+\dot{{\mathbf{{r}}}}_1"] + [rf"\dot{{\mathbf{{r}}}}\,[{q}]&={add(v[j], mV[j], *([] if at_centre else [first[3 + j]]), digits=9)}={number(new_v[j], 9)}\ \mathrm{{km/s}}"
                                                                                      for j, q in enumerate(XYZ)])


def _spin_numbers(T, w, q, name):
    """omega x q written out for omega = (omega_x, 0, omega_z)."""
    T.eq(rf"\omega\times{name}=\begin{{bmatrix}}\omega_y\,q_z-\omega_z\,q_y\\\omega_z\,q_x-\omega_x\,q_z\\\omega_x\,q_y-\omega_y\,q_x\end{{bmatrix}}=\begin{{bmatrix}}-\omega_z\,q_y\\\omega_z\,q_x-\omega_x\,q_z\\\omega_x\,q_y\end{{bmatrix}}"
         rf"={_cross(w, q, 9)}\ \mathrm{{km/s}}")


def _into(T, c, tag):
    """Steps from the inertial state to the new synodic frame."""
    f, a = c.new, c.b
    q, qd, x, xp = *c.qb, c.result[:3], c.result[3:]
    r, v = c.rb
    C, rho, rhod, L = _sub("C", tag), _sub(r"\rho", tag), _sub(r"\dot{\rho}", tag), _sub("L", tag)
    T.head(f"Translation of the origin from {BODY[c.centre]} to the barycentre")
    _barycentre(T, f, a, c.first_b, c.centre, tag, -1, c.x[:3], c.x[3:], r, v, "rho")
    T.head("Position and velocity along the synodic axes")
    T.par("The components along the synodic axes are the scalar products of the position with the rows of the matrix:")
    T.eq(rf"\mathbf{{q}}={C}\,{rho}")
    T.lines([rf"q_{XYZ[j]}&={dot(a.C[j], r, 9, 3)}={number(q[j], 3)}\ \mathrm{{km}}" for j in range(3)])
    T.par(rf"The velocity relative to the rotating axes follows from the product rule and from $\dot{{C}}=-[\omega]_\times C$, derived above:")
    T.eq(rf"\dot{{\mathbf{{q}}}}={C}\,{rhod}+\dot{{C}}\,{rho}={C}\,{rhod}-[\omega]_\times {C}\,{rho}={C}\,{rhod}-\omega\times\mathbf{{q}}")
    Cv = a.C @ v
    T.lines([rf"({C}\,{rhod})_{XYZ[j]}&={dot(a.C[j], v, 9, 9)}={number(Cv[j], 9)}\ \mathrm{{km/s}}" for j in range(3)])
    _spin_numbers(T, a.omega, q, r"\mathbf{q}")
    T.eq(rf"\dot{{\mathbf{{q}}}}={numbers(Cv, 9)}-{_cross(a.omega, q, 9)}={numbers(qd, 9)}\ \mathrm{{km/s}}")
    T.head("Nondimensional state in the synodic frame")
    T.par(rf"The unit of length is the instantaneous distance of the two bodies, $\mathrm{{LU}}={L}={number(a.L, 3)}$ km, and the unit of time is $\mathrm{{TU}}=1/\omega_z={number(a.tu, 3)}$ s. "
          "The nondimensional position is")
    T.eq(rf"\xi=\frac{{\mathbf{{q}}}}{{{L}}}=\frac{{1}}{{{number(a.L, 3)}}}{numbers(q, 3)}={numbers(x, 9)}\ \mathrm{{LU}}")
    T.par(rf"Because the unit of length depends on time, the derivative of $\xi$ follows from the quotient rule. With $d\tau=\omega_z\,dt$, the derivative with respect to $\tau$ is the derivative with "
          rf"respect to $t$ divided by $\omega_z$:")
    T.eq(rf"\frac{{d\xi}}{{dt}}=\frac{{\dot{{\mathbf{{q}}}}\,{L}-\mathbf{{q}}\,\dot{{L}}}}{{{L}^2}}=\frac{{\dot{{\mathbf{{q}}}}-\dot{{L}}\,\xi}}{{{L}}}\quad\Rightarrow\quad"
         rf"\xi'=\frac{{d\xi}}{{d\tau}}=\frac{{\dot{{\mathbf{{q}}}}-\dot{{L}}\,\xi}}{{\omega_z\,{L}}}")
    speed = a.omega[2] * a.L
    T.eq(rf"\omega_z\,{L}={number(speed, 9)}\ \mathrm{{km/s}}\,,\qquad\dot{{L}}\,\xi={number(a.Ldot, 9)}\cdot{numbers(x, 9)}={numbers(a.Ldot * x, 9)}\ \mathrm{{km/s}}")
    T.eq(rf"\dot{{\mathbf{{q}}}}-\dot{{L}}\,\xi={numbers(qd, 9)}-{numbers(a.Ldot * x, 9)}={numbers(qd - a.Ldot * x, 9)}\ \mathrm{{km/s}}")
    T.eq(rf"\xi'=\frac{{1}}{{{number(speed, 9)}}}{numbers(qd - a.Ldot * x, 9)}={numbers(xp, 9)}\ \mathrm{{LU/TU}}")


def _out_of(T, c, tag):
    """Steps from the old synodic frame to the inertial state."""
    f, a = c.old, c.a
    x, xp = c.state[:3], c.state[3:]
    q, qd = c.qa
    r, v = c.ra
    C, rho, rhod, L = _sub("C", tag), _sub(r"\rho", tag), _sub(r"\dot{\rho}", tag), _sub("L", tag)
    T.head(f"Dimensional state from the units of the frame {f.name}")
    T.par(rf"The unit of length is the instantaneous distance of the two bodies, $\mathrm{{LU}}={L}={number(a.L, 3)}$ km, and the unit of time is $\mathrm{{TU}}=1/\omega_z={number(a.tu, 3)}$ s. "
          "The position in kilometres along the synodic axes is")
    T.eq(rf"\mathbf{{q}}={L}\,\xi={number(a.L, 3)}\cdot{numbers(x, 9)}={numbers(q, 3)}\ \mathrm{{km}}")
    T.par(rf"Because ${L}$ depends on time, the velocity follows from the product rule. With $d\tau=\omega_z\,dt$, the derivative $d\xi/dt$ equals $\omega_z\,\xi'$:")
    T.eq(rf"\dot{{\mathbf{{q}}}}={L}\,\frac{{d\xi}}{{dt}}+\dot{{L}}\,\xi=\omega_z\,{L}\,\xi'+\dot{{L}}\,\xi")
    speed = a.omega[2] * a.L
    T.eq(rf"\dot{{\mathbf{{q}}}}={number(speed, 9)}\cdot{numbers(xp, 9)}+{_paren(number(a.Ldot, 9))}\cdot{numbers(x, 9)}={numbers(qd, 9)}\ \mathrm{{km/s}}")
    T.head("Rotation into the inertial axes")
    T.par(rf"The rows of ${C}$ are orthonormal, so that ${C}\,{C}^T=I$ and the transpose is the inverse. The columns of ${C}^T$ are the synodic unit vectors:")
    T.eq(rf"\mathbf{{q}}={C}\,{rho}\quad\Rightarrow\quad {rho}={C}^T\mathbf{{q}}")
    T.lines([rf"{rho}\,[{XYZ[j]}]&={dot(a.C[:, j], q, 9, 3)}={number(r[j], 3)}\ \mathrm{{km}}" for j in range(3)])
    T.par(r"For the velocity, $\mathbf{q}=C\,\rho$ is differentiated with $\dot{C}=-[\omega]_\times C$ from above. Adding $\omega\times\mathbf{q}$ to both sides and multiplying by $C^T$ from the left yields")
    T.eq(rf"\dot{{\mathbf{{q}}}}={C}\,{rhod}+\dot{{C}}\,{rho}={C}\,{rhod}-\omega\times\mathbf{{q}}\quad\Rightarrow\quad {rhod}={C}^T\left(\dot{{\mathbf{{q}}}}+\omega\times\mathbf{{q}}\right)")
    _spin_numbers(T, a.omega, q, r"\mathbf{q}")
    total = qd + np.cross(a.omega, q)
    T.eq(rf"\dot{{\mathbf{{q}}}}+\omega\times\mathbf{{q}}={numbers(qd, 9)}+{_cross(a.omega, q, 9)}={numbers(total, 9)}\ \mathrm{{km/s}}")
    T.lines([rf"{rhod}\,[{XYZ[j]}]&={dot(a.C[:, j], total, 9, 9)}={number(v[j], 9)}\ \mathrm{{km/s}}" for j in range(3)])
    T.head(f"Translation of the origin from the barycentre to {BODY[c.centre]}")
    _barycentre(T, f, a, c.first_a, c.centre, tag, 1, r, v, c.x[:3], c.x[3:], "rho")


def _angles_of(T, C, turned):
    """The matrix as the three rotations of the picture."""
    p, i, u, lock = R.euler_angles(C, "313")
    T.eq(rf"C_{{33}}=\cos i={number(C[2, 2], 9)}\quad\Rightarrow\quad i={number(np.degrees(i), 4)}^\circ")
    if lock:
        T.par(rf"The two $z$-axes are parallel, and a single rotation about them by the angle ${number(np.degrees(p) % 360, 4)}^\circ$ is sufficient.")
        return
    T.eq(rf"\tan\Omega=\frac{{C_{{31}}}}{{-C_{{32}}}}=\frac{{{number(C[2, 0], 9)}}}{{{number(-C[2, 1], 9)}}}\ \Rightarrow\ \Omega={number(np.degrees(p) % 360, 4)}^\circ\,,\qquad"
         rf"\tan u=\frac{{C_{{13}}}}{{C_{{23}}}}=\frac{{{number(C[0, 2], 9)}}}{{{number(C[1, 2], 9)}}}\ \Rightarrow\ u={number(np.degrees(u) % 360, 4)}^\circ")
    T.par(turned + r" The angle $\Omega$ leads to the line of intersection of the two planes, $i$ is the angle between the planes, and $u$ leads from the line of intersection to the new "
          r"$x$-axis (Curtis, eq. (4.39)). These formulas are derived on the tab <b>Angles from a matrix</b>.")


def _standing(T, f, tag):
    p1, p2 = (BODY[q] for q in f.pair)
    mu = _sub(r"\mu", tag)
    T.head("Verification: " + " and ".join(p1_p2 for p1_p2 in (p1, p2)) + " are at rest")
    T.par(rf"Relative to the origin of the synodic frame, the position of {p2} is $\rho=\mathbf{{R}}-{mu}\mathbf{{R}}=(1-{mu})\,\mathbf{{R}}$, and that of {p1} is $\rho=-{mu}\,\mathbf{{R}}$. Let $s$ denote either "
          r"factor. With $\mathbf{R}=L\,\hat{\mathbf{x}}$ and $\mathbf{V}=\dot{L}\,\hat{\mathbf{x}}+L\,\omega_z\,\hat{\mathbf{y}}$, the transformation yields")
    T.lines([r"\mathbf{q}&=C\,s\,\mathbf{R}=s\,(L,\,0,\,0)\quad\Rightarrow\quad\xi=(s,\,0,\,0)",
             r"\dot{\mathbf{q}}&=C\,s\,\mathbf{V}-\omega\times\mathbf{q}=s\,(\dot{L},\,\omega_z L,\,0)-s\,(0,\,\omega_z L,\,0)=s\,(\dot{L},\,0,\,0)",
             r"\xi'&=\frac{\dot{\mathbf{q}}-\dot{L}\,\xi}{\omega_z\,L}=\frac{s\,(\dot{L},0,0)-\dot{L}\,(s,0,0)}{\omega_z\,L}=0"])
    T.par(rf"Hence {p1} is at rest at $x=-{mu}$ and {p2} is at rest at $x=1-{mu}$, as in the CR3BP, although their distance varies with time. This property is the reason for the "
          "time-dependent unit of length.")


def date_html(c, date, theme, clock="00:00"):
    """The derivation for a synodic.Conversion c."""
    T = Text(theme)
    two = c.old.synodic and c.new.synodic
    ta, tb = (c.old.key.replace("*", ""), c.new.key.replace("*", "")) if two else ("", "")
    if two and ta == tb:
        ta, tb = "1", "2"
    T.title(f"{c.old.name} → {c.new.name}")
    T.par(f"The state of a spacecraft at the epoch {date}, {clock} UTC, is transformed with the positions and velocities of the bodies from the ephemeris DE440.")
    unit = lambda f: (r"\mathrm{LU,\ LU/TU}" if f.synodic else r"\mathrm{km,\ km/s}")  # noqa: E731
    d = lambda f: (9, 9) if f.synodic else (3, 9)  # noqa: E731
    T.eq(rf"{numbers_state(c.state, *d(c.old))}\ {unit(c.old)}\quad\rightarrow\quad{numbers_state(c.result, *d(c.new))}\ {unit(c.new)}")
    if c.old.key == c.new.key:
        T.par("The two frames are identical, and the state remains unchanged. A different frame can be selected under To.")
        return T.html()
    T.head("Outline of the transformation", False)
    middle = f"{c.axes} axes with {BODY[c.centre]} at the origin"
    if two:
        T.par(f"Both frames rotate, and their units of length depend on time. The transformation is therefore carried out through an inertial frame: from the frame {c.old.name} "
              f"to {middle}, and from there to the frame {c.new.name}.")
        T.par(r"The symbols $\mathbf{R}$, $L$, $C$, $\omega$ and $\mu$ refer to the first frame until the state is given in the inertial axes, and to the second frame thereafter.")
    elif c.new.synodic:
        T.par("The transformation has four parts: the translation of the origin to the barycentre, the rotation of the axes, the velocity term due to their angular velocity, and the "
              "conversion to nondimensional units.")
    elif c.old.synodic:
        T.par("The transformation has four parts: the conversion to kilometres and seconds, the velocity term due to the angular velocity of the axes, the rotation back to the inertial axes, "
              "and the translation of the origin from the barycentre.")
    else:
        _inertial(T, c)
        T.head("Sources")
        T.par(DATE_SOURCES["inertial"])
        return T.html()
    if c.old.synodic:
        T.lines([r"\mathbf{q}&=L\,\xi\,,\qquad\dot{\mathbf{q}}=\omega_z\,L\,\xi'+\dot{L}\,\xi",
                 r"\mathbf{r}&=C^T\mathbf{q}+\mathbf{b}\,,\qquad\dot{\mathbf{r}}=C^T(\dot{\mathbf{q}}+\omega\times\mathbf{q})+\dot{\mathbf{b}}"])
    if c.new.synodic:
        T.lines([r"\mathbf{q}&=C\,(\mathbf{r}-\mathbf{b})\,,\qquad\dot{\mathbf{q}}=C\,(\dot{\mathbf{r}}-\dot{\mathbf{b}})-\omega\times\mathbf{q}",
                 r"\xi&=\frac{\mathbf{q}}{L}\,,\qquad\xi'=\frac{\dot{\mathbf{q}}-\dot{L}\,\xi}{\omega_z\,L}"])
    T.par(r"Here $\xi$ and $\xi'$ are the nondimensional synodic position and velocity, and $\mathbf{q}$ is the position in kilometres along the synodic axes. The rows of $C$ are the synodic unit "
          r"vectors, $\mathbf{b}$ is the position of the barycentre, $L$ is the distance of the two bodies, and $\omega$ is the angular velocity of the axes. "
          "Each quantity is derived and evaluated in the following sections.")
    if c.old.synodic:
        _axes(T, c.old, c.a, c.axes, "", False)
        _out_of(T, c, "")
    if c.new.synodic:
        _axes(T, c.new, c.b, c.axes, "", c.old.synodic)
        _into(T, c, "")
    if two:
        T.head("The combined rotation from the first to the second frame")
        A, B = _sub("C", ta), _sub("C", tb)
        T.par(rf"In this section an index distinguishes the two frames. The transpose ${A}^T$ leads from the axes of the first frame to the inertial axes, and ${B}$ leads from there to the axes of the "
              "second frame. Each element of the product is the scalar product of a unit vector of the second frame with one of the first:")
        T.eq(rf"C={B}\,{A}^T={numbers(c.C, 9)}")
        _angles_of(T, c.C, "The figure shows these three rotations.")
        T.par("With this matrix, the transformation of the position is a single equation. Its last term is the vector from the barycentre of the second pair to that of the first pair, along the new "
              "axes and in the new unit of length:")
        T.eq(rf"\xi_{{\mathrm{{{tb}}}}}=\frac{{1}}{{{_sub('L', tb)}}}\left[{_sub('L', ta)}\,C\,\xi_{{\mathrm{{{ta}}}}}+{B}\left({_sub(chr(92) + 'mathbf{b}', ta)}-{_sub(chr(92) + 'mathbf{b}', tb)}\right)\right]")
    else:
        T.head("The rotation shown in the figure")
        T.par(r"Any direction cosine matrix is the product of three elementary rotations, $C=R_3(u)\,R_1(i)\,R_3(\Omega)$ (Curtis, eq. (4.37)), here from the " + ("inertial to the synodic axes." if c.new.synodic else "synodic to the inertial axes.")
              + " The three angles follow from the elements of the third row and of the third column:")
        _angles_of(T, c.C, "")
    f = c.new if c.new.synodic else c.old
    _standing(T, f, "")
    T.head("The inverse transformation")
    T.par("The inverse transformation consists of the same steps in reverse order:")
    if c.new.synodic:
        T.lines([r"\mathbf{q}&=L\,\xi\,,\qquad\dot{\mathbf{q}}=\omega_z\,L\,\xi'+\dot{L}\,\xi", r"\mathbf{r}&=C^T\mathbf{q}+\mathbf{b}\,,\qquad\dot{\mathbf{r}}=C^T(\dot{\mathbf{q}}+\omega\times\mathbf{q})+\dot{\mathbf{b}}"])
    else:
        T.lines([r"\mathbf{q}&=C\,(\mathbf{r}-\mathbf{b})\,,\qquad\dot{\mathbf{q}}=C\,(\dot{\mathbf{r}}-\dot{\mathbf{b}})-\omega\times\mathbf{q}", r"\xi&=\frac{\mathbf{q}}{L}\,,\qquad\xi'=\frac{\dot{\mathbf{q}}-\dot{L}\,\xi}{\omega_z\,L}"])
    T.head("Remarks")
    T.par(r"A state of the CR3BP that is transformed with these equations at a given epoch is an initial guess for the ephemeris model and has to be refined there (Dei Tos and Topputo, "
          r"Section 3.1). In their eq. (4) the unit of time is defined by the mean motion $\bar{n}$ instead of $\omega_z$; the velocity $\xi'$ then differs by the factor $\omega_z/\bar{n}$.")
    if "SE" in (c.old.key, c.new.key):
        T.par("The smaller primary of the frame Sun–Earth synodic is the barycentre of the Earth and the Moon, as in the Sun–Earth CR3BP of the other pages. In the frame Sun–Earth alone it is the "
              "Earth, which revolves about this barycentre once per month at a distance between 4300 and 4950 km (from DE440).")
    T.head("Sources")
    T.par(DATE_SOURCES["two" if two else "one"])
    return T.html()


def numbers_state(s, dr, dv):
    return R.matrix_tex([[number(q, dr if j < 3 else dv)] for j, q in enumerate(s)])


def _inertial(T, c):
    r, v = c.rb
    turn = c.old.axes != c.new.axes
    move = c.old.centre != c.new.centre
    T.par("The axes of both frames have constant directions, and the velocity therefore contains no rotation term. " +
          ("The origin is translated" if move else "The origin is unchanged") + (", and the axes are rotated once by the obliquity, the angle between the equator and the ecliptic." if turn else ", and the axes are identical."))
    if move:
        T.head(f"Translation of the origin from {BODY[c.old.centre]} to {BODY[c.new.centre]}")
        T.par(rf"Let $\mathbf{{s}}$ be the position of {BODY[c.new.centre]} relative to {BODY[c.old.centre]} from the ephemeris JPL DE440. Subtracting the state $\mathbf{{s}}$, $\dot{{\mathbf{{s}}}}$ component by component gives")
        T.lines([r"\rho&=\mathbf{r}-\mathbf{s}"] + [rf"\rho\,[{q}]&={add(c.x[j], -c.first_b[j], digits=3)}={number(r[j], 3)}\ \mathrm{{km}}" for j, q in enumerate(XYZ)])
        T.lines([r"\dot{\rho}&=\dot{\mathbf{r}}-\dot{\mathbf{s}}"] + [rf"\dot{{\rho}}\,[{q}]&={add(c.x[3 + j], -c.first_b[3 + j], digits=9)}={number(v[j], 9)}\ \mathrm{{km/s}}" for j, q in enumerate(XYZ)])
    if turn:
        s = 1 if c.new.axes == "ECLIPJ2000" else -1
        turn_ = R.Turn(1, "ε", what="about x, the direction of the vernal equinox, which lies in both planes", sign=s)
        T.head(f"The elementary rotation ${turn_.tex()}$")
        q = _turn(T, 0, turn_, R.OBLIQUITY, r, {})
        T.par(r"The angle $\varepsilon=84381.448''=23.4393^\circ$ is the obliquity of the ecliptic at J2000 used in SPICE. The matrix is constant, $\dot{C}=0$, and the velocity is therefore "
              "transformed with the same matrix:")
        T.eq(rf"\dot{{\mathbf{{r}}}}_1=C\,\dot{{\mathbf{{r}}}}_0={numbers(c.C, 6)}{numbers(v, 9)}={numbers(c.result[3:], 9)}\ \mathrm{{km/s}}")
        assert np.allclose(q, c.result[:3], rtol=0, atol=1e-6 * (1 + np.linalg.norm(q)))


BOOK = "Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014)"
KOON = "Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design"
SCHAUB = "Schaub and Junkins, Analytical Mechanics of Aerospace Systems (2002)"
DEITOS = "Dei Tos and Topputo, Adv. Space Res. 59 (2017) 2117"
PAVLAK = "Pavlak, PhD thesis, Purdue University (2013)"
LUO = "Luo and Yang, Prog. Aerosp. Sci. 89 (2017) 23"
TWO_VECTOR = ("The axes and the velocity are compared in the tests of the software with frames of SPICE that are defined by two vectors (NAIF, SPICE Frames Required Reading, "
              "Two-Vector Frames).")
DATE_SOURCES = {
    "one": f"{DEITOS}: the transformation is eq. (1), the barycentre and the distance are eq. (2) and the axes eq. (3), where the vector product for the third axis is printed in the opposite order; eq. (4) defines the unit of time by the mean motion. {PAVLAK}: "
           "instantaneous axes, eqs. (2.53)–(2.55), and transformation of the state, eqs. (2.56)–(2.62), in which the component $\\omega_x$ is neglected. " + f"{SCHAUB}: derivatives of the unit "
           f"vectors, eq. (3.22), and of the matrix, eq. (3.27). {BOOK}: Euler angles, eqs. (4.37) and (4.39). " + TWO_VECTOR,
    "two": f"{KOON}: transformation between two rotating frames through inertial axes, eqs. (5.3.15)–(5.3.21), for circular orbits. {DEITOS}: barycentre, distance and axes from the ephemeris, "
           f"eqs. (2) and (3). {PAVLAK}: instantaneous axes and transformation of the state, eqs. (2.53)–(2.62), in which the component $\\omega_x$ is neglected. " + f"{SCHAUB}: derivatives of the "
           f"unit vectors, eq. (3.22), and of the matrix, eq. (3.27). {BOOK}: Euler angles, eqs. (4.37) and (4.39). " + TWO_VECTOR,
    "inertial": f"NAIF, SPICE Frames Required Reading: definition of the frames J2000 and ECLIPJ2000. {BOOK}: elementary rotation, eq. (4.32). The transformation is compared with SPICE in the tests "
                "of the software.",
}
WHERE = {
    "perifocal": "the product is eq. (4.47) and its elements are eq. (4.48); eq. (4.49) is the transpose",
    "rsw": r"the same matrix as eqs. (4.47) and (4.48), with $u=\omega+\nu$ in place of $\omega$",
    "enu": "the matrix is eq. (5.62a), where the local sidereal time is used in place of the longitude, and the direction cosines of azimuth and elevation are eq. (5.58)",
    "earthfixed": "velocity in a moving frame, eq. (1.66)",
    "rotating": f"velocity in a moving frame, eq. (1.66). {KOON}: position and velocity in the rotating frame, eqs. (2.3.1)–(2.3.3), written there from the rotating to the inertial frame",
    "em_se": f"velocity in a moving frame, eq. (1.66), and data of the Moon, Table A.1. {KOON}: transformation between two rotating frames, eqs. (5.3.15)–(5.3.21). Boudad, PhD thesis, Purdue "
             "University (2022): transformation from the Earth–Moon to the Sun–Earth frame, eqs. (2.13)–(2.15); the angle of the Moon there, $\\pi$ minus the angle of the Sun by eq. (2.12), is the "
             "$\\theta$ used here. Wakker, Fundamentals of Astrodynamics, TU Delft (2015): mean synodic month, p. 257",
    "euler": "3-1-3 is the classical Euler sequence, eq. (4.37); 3-2-1 is the sequence of yaw, pitch and roll, eq. (4.40)",
}


def sources(key):
    moving = key in ("earthfixed", "rotating", "em_se")
    return (f"{BOOK}: direction cosine matrix, eqs. (4.23)–(4.31); elementary rotations $R_1$, $R_2$ and $R_3$, eqs. (4.32)–(4.34); quaternion, eq. (9.146)" + (f"; {WHERE[key]}" if key in WHERE else "")
            + f". {SCHAUB}: composition of rotations, eq. (3.20); " + ("transport theorem, eq. (3.22), and derivative of the matrix, eq. (3.27); " if moving else "")
            + "principal rotation, Theorem 3.1 and eqs. (3.60)–(3.73). " + (f"{PAVLAK}: matrix of the state, eq. (2.51). {LUO}: linear covariance mapping, eq. (16). " if moving else "")
            + "The twelve sequences, the axis and angle, the quaternion and the $6\\times6$ matrix are compared with SPICE in the tests of the software.")


# ------------------------------------------------------------------ reading a matrix
def read_matrix(text):
    """Nine numbers from pasted text (NumPy, MATLAB, spaces or commas) as a 3 x 3 array."""
    found = re.findall(r"[-+−]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", text.replace("−", "-"))
    if len(found) != 9:
        raise ValueError(f"A matrix has nine numbers; {len(found)} found.")
    return np.array([float(q) for q in found]).reshape(3, 3)


def _worked(T, C, axes):
    """The three angles of one sequence, element by element."""
    s = R.Sequence.of(axes, "αβγ")
    T.eq(rf"C={s.product_tex()}={R.matrix_tex([[R.tex(p) for p in row] for row in s.expressions()])}")
    a, b, c, lock = R.euler_angles(C, axes)
    deg = lambda q: number(np.degrees(q), 6) + r"^\circ"  # noqa: E731
    n = lambda j, k: number(C[j - 1, k - 1])  # noqa: E731
    if axes == "313":
        T.par(r"The element $C_{33}=\cos\beta$ depends on a single angle. The angle $\beta$ is defined between $0$ and $180^\circ$ and is therefore determined by its cosine:")
        T.eq(rf"\cos\beta=C_{{33}}={n(3, 3)}\quad\Rightarrow\quad\beta={deg(b)}")
        if lock:
            T.par(rf"For this matrix $\sin\beta=0$, and the other elements of the third row and of the third column vanish. Only the sum or the difference of the two remaining angles is determined. With the convention $\gamma=0$, $\alpha={deg(a)}$.")
            return
        T.par(r"In the third row, the quotient of two elements eliminates $\sin\beta$, which is positive for $0<\beta<180^\circ$. The corresponding quotient in the third column yields $\gamma$ (Curtis, eq. (4.39) and "
              "Algorithm 4.3):")
        T.lines([rf"\frac{{C_{{31}}}}{{-C_{{32}}}}&=\frac{{\sin\alpha\,\sin\beta}}{{\cos\alpha\,\sin\beta}}=\tan\alpha\,,\quad\alpha=\mathrm{{atan2}}(C_{{31}},\,-C_{{32}})=\mathrm{{atan2}}({n(3, 1)},\ {number(-C[2, 1])})={deg(a)}",
                 rf"\frac{{C_{{13}}}}{{C_{{23}}}}&=\frac{{\sin\gamma\,\sin\beta}}{{\cos\gamma\,\sin\beta}}=\tan\gamma\,,\quad\gamma=\mathrm{{atan2}}(C_{{13}},\,C_{{23}})=\mathrm{{atan2}}({n(1, 3)},\ {n(2, 3)})={deg(c)}"])
    else:
        T.par(r"The element $C_{13}=-\sin\beta$ depends on a single angle. The angle $\beta$ is defined between $-90^\circ$ and $90^\circ$ and is therefore determined by its sine:")
        T.eq(rf"\sin\beta=-C_{{13}}={number(-C[0, 2])}\quad\Rightarrow\quad\beta={deg(b)}")
        if lock:
            T.par(rf"For this matrix $\cos\beta=0$, and the other elements of the first row and of the third column vanish. Only the sum or the difference of the two remaining angles is determined. With the convention $\gamma=0$, $\alpha={deg(a)}$.")
            return
        T.par(r"In the first row, the quotient of two elements eliminates $\cos\beta$, which is positive for $|\beta|<90^\circ$. The corresponding quotient in the third column yields $\gamma$ (Curtis, eq. (4.42) and "
              "Algorithm 4.4):")
        T.lines([rf"\frac{{C_{{12}}}}{{C_{{11}}}}&=\frac{{\cos\beta\,\sin\alpha}}{{\cos\beta\,\cos\alpha}}=\tan\alpha\,,\quad\alpha=\mathrm{{atan2}}(C_{{12}},\,C_{{11}})=\mathrm{{atan2}}({n(1, 2)},\ {n(1, 1)})={deg(a)}",
                 rf"\frac{{C_{{23}}}}{{C_{{33}}}}&=\frac{{\sin\gamma\,\cos\beta}}{{\cos\gamma\,\cos\beta}}=\tan\gamma\,,\quad\gamma=\mathrm{{atan2}}(C_{{23}},\,C_{{33}})=\mathrm{{atan2}}({n(2, 3)},\ {n(3, 3)})={deg(c)}"])


def inverse_html(C, theme):
    T = Text(theme)
    err, det = float(np.linalg.norm(C @ C.T - np.eye(3))), float(np.linalg.det(C))
    T.eq(f"C={numbers(C)}")
    T.head("Verification of the rotation matrix", False)
    T.par(r"The rows of a rotation matrix are orthonormal, so that $C\,C^T$ equals the identity, and its determinant is $+1$ for right-handed axes (Schaub and Junkins, eqs. (3.9) and (3.14)).")
    T.eq(rf"C\,C^T={numbers(C @ C.T)}\,,\qquad\det C={det:.9f}")
    if err > 1e-2 or det < 0:
        T.par("<b>The matrix is not a rotation matrix.</b> " + ("Its rows are orthonormal, but the determinant is negative: the matrix contains a reflection, for example because one axis has the wrong sign."
                                                                 if err <= 1e-2 else "Its rows are not orthonormal."))
        return T.html()
    if err > 1e-9:
        U, _s, Vt = np.linalg.svd(C)
        C = U @ Vt
        T.par(r"The rows are orthonormal only to the accuracy of the rounded elements. The angles below refer to the matrix $U\,V^T$ from the singular value decomposition $C=U\,\Sigma\,V^T$, which is "
              "exactly orthogonal as the product of two orthogonal matrices.")
    else:
        T.par(r"Both conditions are satisfied to numerical accuracy, and the matrix is a rotation matrix.")
    T.head("Euler angles of the sequence 3-1-3", False)
    T.par(r"This is the sequence of the orbital elements: for the matrix from inertial to perifocal axes, $\alpha=\Omega$, $\beta=i$ and $\gamma=\omega$ (Curtis, eq. (4.47)). The product of the three "
          "elementary rotations is")
    _worked(T, C, "313")
    T.par("The function atan2 takes the numerator and the denominator as separate arguments. Their signs determine the quadrant, which the quotient alone does not.")
    T.head("Euler angles of the sequence 3-2-1", False)
    T.par(r"These are the yaw angle $\alpha$, the pitch angle $\beta$ and the roll angle $\gamma$ of a spacecraft or an aircraft (Curtis, eq. (4.40)):")
    _worked(T, C, "321")
    _one_rotation(T, C)
    T.head("Euler angles of all twelve sequences", False)
    T.par("The remaining sequences are treated in the same way: a single element determines the second angle, and two quotients of elements determine the first and the third.")
    T.out.append("<table cellspacing='0' cellpadding='4'><tr><td><b>Order</b></td><td><b>Product</b></td>"
                 + "".join(rf"<td align='right'>$\{q}$</td>" for q in ("alpha", "beta", "gamma")) + "<td></td></tr>")
    for axes in R.EULER_SEQUENCES:
        a, b, c, lock = R.euler_angles(C, axes)
        cells = "".join(rf"<td align='right'>${number(np.degrees(q), 6)}^\circ$</td>" for q in (a, b, c))
        T.out.append(f"<tr><td>{'-'.join(axes)}</td><td>${R.Sequence.of(axes, 'αβγ').product_tex()}$</td>{cells}"
                     f"<td>{'gimbal lock: the third angle is set to 0' if lock else ''}</td></tr>")
    T.out.append("</table>")
    T.head("Sources")
    T.par(f"{BOOK}: sequences of rotations and their angles, Section 4.5, eqs. (4.37)–(4.42); quaternion, eq. (9.146). {SCHAUB}: orthogonality and determinant, eqs. (3.9)–(3.14); principal "
          "rotation, Theorem 3.1 and eqs. (3.60)–(3.73).")
    return T.html()
