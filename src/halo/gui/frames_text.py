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
    T.head("One vector in two sets of axes")
    T.par(r"A vector does not depend on the axes. Only its components do. Let $\hat{\mathbf{x}},\hat{\mathbf{y}},\hat{\mathbf{z}}$ be the old axes and "
          r"$\hat{\mathbf{x}}',\hat{\mathbf{y}}',\hat{\mathbf{z}}'$ the new ones. The same vector is written with both:")
    T.eq(r"\mathbf{r}=x\,\hat{\mathbf{x}}+y\,\hat{\mathbf{y}}+z\,\hat{\mathbf{z}}=x'\,\hat{\mathbf{x}}'+y'\,\hat{\mathbf{y}}'+z'\,\hat{\mathbf{z}}'")
    T.par(r"Take the dot product of both sides with $\hat{\mathbf{x}}'$. On the right only $x'$ is left, because "
          r"$\hat{\mathbf{x}}'\cdot\hat{\mathbf{x}}'=1$ and $\hat{\mathbf{y}}'\cdot\hat{\mathbf{x}}'=\hat{\mathbf{z}}'\cdot\hat{\mathbf{x}}'=0$. "
          r"The same with $\hat{\mathbf{y}}'$ and $\hat{\mathbf{z}}'$:")
    T.lines([rf"{q}'&=({h}'\cdot\hat{{\mathbf{{x}}}})\,x+({h}'\cdot\hat{{\mathbf{{y}}}})\,y+({h}'\cdot\hat{{\mathbf{{z}}}})\,z" for q, h in zip(XYZ, HAT)])
    T.par("These three lines are a matrix times a column:")
    T.eq(r"\begin{bmatrix}x'\\y'\\z'\end{bmatrix}=C\begin{bmatrix}x\\y\\z\end{bmatrix}\,,\qquad C="
         + R.matrix_tex([[rf"{h}'\cdot{g}" for g in HAT] for h in HAT]))
    T.par("The dot product of two unit vectors is the cosine of the angle between them, hence the name direction cosine matrix. "
          "Each row holds one new axis, written in the old ones.")


def _turn(T, k, turn, angle, before, seen, first="x"):
    """One elementary rotation: from the turned unit vectors to its matrix and to the new components. Returns them."""
    a, b, c = TURNS[turn.axis]
    ang = turn.angle_tex()
    full = float(turn.full(angle))
    M, rows, values = R.elementary(turn.axis, full), turn.symbolic(), {turn.name: angle}
    old = [rf"{h}_{{{k}}}" for h in HAT]
    new = [rf"{h}_{{{k + 1}}}" for h in HAT]
    what = turn.what or f"about the axis {XYZ[c]}"
    T.par(rf"The axes turn {what}, by the angle ${ang}={number(np.degrees(full), 4)}^\circ$.")
    known = seen.get(turn.axis)
    if known is None:
        T.par(rf"The axis ${old[c]}$ stands still. The axis ${old[a]}$ moves towards ${old[b]}$: after the turn it has the part $\cos{_of(ang)}$ along "
              rf"${old[a]}$ and the part $\sin{_of(ang)}$ along ${old[b]}$. The axis ${old[b]}$ makes the same turn and starts $90^\circ$ ahead, so its parts are "
              rf"$\cos(90^\circ+a)=-\sin a$ and $\sin(90^\circ+a)=\cos a$ with $a={ang}$:")
        moved = [None] * 3
        moved[a] = rf"{new[a]}&=\cos{_of(ang)}\,{old[a]}+\sin{_of(ang)}\,{old[b]}"
        moved[b] = rf"{new[b]}&=-\sin{_of(ang)}\,{old[a]}+\cos{_of(ang)}\,{old[b]}"
        moved[c] = rf"{new[c]}&={old[c]}"
        T.lines(moved)
        seen[turn.axis] = k + 1
    else:
        T.par(rf"This is a turn about the axis ${XYZ[c]}$ again, as in turn {known}: the axis ${old[c]}$ stands still and ${old[a]}$ moves towards ${old[b]}$.")
    if turn.offset:
        s = "" if turn.offset == 90 else "-"
        n = turn.angle_tex().replace(r"90^\circ+", "").replace(r"90^\circ-", "")
        T.par(rf"Here $\cos({ang})={'-' if turn.offset == 90 else ''}\sin{n}$ and $\sin({ang})=\cos{n}$, from "
              rf"$\cos(p{'+' if not s else '-'}q)=\cos p\,\cos q{'-' if not s else '+'}\sin p\,\sin q$ and "
              rf"$\sin(p{'+' if not s else '-'}q)=\sin p\,\cos q{'+' if not s else '-'}\cos p\,\sin q$ with $p=90^\circ$.")
    elif turn.sign < 0:
        n = turn.angle_tex().lstrip("-")
        T.par(rf"Here $\cos(-{n})=\cos{n}$ and $\sin(-{n})=-\sin{n}$.")
    comp = [f"{q}_{{{k}}}" for q in XYZ]
    out = [f"{q}_{{{k + 1}}}" for q in XYZ]
    T.par("The new components are the dot products of the vector with the new axes:")
    T.lines([rf"{out[j]}&=\mathbf{{r}}\cdot{new[j]}={_row(rows[j], comp)}" for j in range(3)])
    T.par("Written as a matrix, in symbols and in numbers:")
    T.eq(rf"{turn.tex()}={R.matrix_tex([[R.tex(p) for p in row] for row in rows])}={numbers(M)}")
    after = M @ before
    d = digits_for(before, after)
    T.par("With the vector of this page:")
    T.lines([rf"{out[j]}&={_row_numbers(rows[j], values, before, d)}" + ("" if _same(rows[j]) else f"={number(after[j], d)}") for j in range(3)])
    return after


def _product(T, sequence, angles, vector):
    """The product of the turns, two matrices at a time, element by element."""
    turns, n = sequence.turns, len(sequence.turns)
    T.head("The product of the turns")
    T.par("Each turn starts from the components that the turn before has left:")
    T.eq(r"\,,\qquad ".join(rf"\mathbf{{r}}_{{{k + 1}}}={t.tex()}\,\mathbf{{r}}_{{{k}}}" for k, t in enumerate(turns)))
    T.par("Put the first line into the second" + (" and the second into the third" if n == 3 else "") + ":")
    nested = r"\mathbf{r}_0"
    for t in turns:
        nested = rf"{t.tex()}\,\mathbf{{r}}_0" if nested == r"\mathbf{r}_0" else rf"{t.tex()}\left({nested}\right)"
    T.eq(rf"\mathbf{{r}}_{{{n}}}={nested}=C\,\mathbf{{r}}_0\,,\qquad C={sequence.product_tex()}")
    T.par("The brackets of a matrix product may be moved, the order may not. So the first turn stands on the right, next to the vector.")
    P = turns[0].symbolic()
    for k, t in enumerate(turns[1:], 1):
        last = k == n - 1
        name, right = ("C" if last else "A"), (turns[0].tex() if k == 1 else "A")
        T.par((f"First the two matrices on the right, $A={t.tex()}\\,{right}$. " if n == 3 and k == 1 else f"Then $C={t.tex()}\\,{right}$. " if n == 3 else
               f"$C={t.tex()}\\,{right}$. ") + ("The element $A_{jk}$" if not last else "The element $C_{jk}$")
              + " is row $j$ of the left matrix times column $k$ of the right one:")
        Q = R.multiply(t.symbolic(), P)
        T.lines(_nine(name, t.symbolic(), P, Q))
        T.eq(rf"{name}={R.matrix_tex([[R.tex(p) for p in row] for row in Q])}")
        P = Q
    values = {t.name: a for t, a in zip(turns, angles)}
    C = sequence.matrix(angles)
    T.par("Now the numbers. The sines and cosines are")
    T.lines([rf"\cos {R.GREEK.get(q, q)}&={number(np.cos(a), 6)}\,,\qquad\sin {R.GREEK.get(q, q)}={number(np.sin(a), 6)}" for q, a in values.items()])
    T.par("and with them the nine elements:")
    T.lines([rf"C_{{{j + 1}{k + 1}}}&={_element_numbers(P[j][k], values)}" + (f"={number(C[j, k])}" if sum(len(q) for q in P[j][k]) > 1 else "") for j in range(3) for k in range(3)])
    T.eq(f"C={numbers(C)}")
    new = C @ vector
    d = digits_for(vector, new)
    T.par("One multiplication by $C$ does what the turns did one after the other. Row times column:")
    T.lines([rf"{XYZ[j]}_{{{n}}}&=C_{{{j + 1}1}}\,x_0+C_{{{j + 1}2}}\,y_0+C_{{{j + 1}3}}\,z_0={dot(C[j], vector, 6, d)}={number(new[j], d)}" for j in range(3)])


def _velocity(T, C, w, r0, v0, r1, old, new, turn, angle):
    """The velocity seen from axes that turn about z at w [rad/s]; r0, v0 in the old and r1 in the new axes."""
    v1 = C @ v0 - np.cross([0, 0, w], r1)
    T.head("The velocity: these axes turn")
    T.par(rf"The components ${old}$ and the matrix $C$ both change with time. The first component is $C_{{11}}x_0+C_{{12}}y_0+C_{{13}}z_0$; the product rule gives "
          r"$C_{11}\dot{x}_0+\dot{C}_{11}x_0+\ldots$ The same holds for all three:")
    T.eq(rf"{new}=C\,{old}\quad\Rightarrow\quad\dot{{\mathbf{{r}}}}_1=C\,\dot{{\mathbf{{r}}}}_0+\dot{{C}}\,{old}")
    T.par(rf"Write $a$ for the angle of the turn, here $a={turn.angle_tex()}$, and $\omega=\dot{{a}}={power(w, 9)}$ rad/s for its rate. With the chain rule, "
          r"$d(\cos a)/dt=-\omega\,\sin a$ and $d(\sin a)/dt=\omega\,\cos a$, each element becomes")
    T.eq(r"C=\begin{bmatrix}\cos a&\sin a&0\\-\sin a&\cos a&0\\0&0&1\end{bmatrix}\quad\Rightarrow\quad"
         r"\dot{C}=\begin{bmatrix}-\omega\,\sin a&\omega\,\cos a&0\\-\omega\,\cos a&-\omega\,\sin a&0\\0&0&0\end{bmatrix}")
    T.par(r"The first row of $\dot{C}$ is $\omega$ times the second row of $C$, the second row is $-\omega$ times the first. As a product:")
    T.eq(r"\dot{C}=\begin{bmatrix}0&\omega&0\\-\omega&0&0\\0&0&0\end{bmatrix}C=-[\omega]_\times C\,,\qquad"
         r"[\omega]_\times=\begin{bmatrix}0&-\omega&0\\\omega&0&0\\0&0&0\end{bmatrix}")
    T.par(rf"$[\omega]_\times$ times a column is the cross product with the vector $\omega=(0,0,\omega_z)$, whose third component $\omega_z$ is written $\omega$ in the matrix. Since $C\,{old}={new}$,")
    T.eq(rf"\dot{{C}}\,{old}=-[\omega]_\times\,{new}=-\omega\times{new}=-\begin{{bmatrix}}0\cdot z_1-\omega\,y_1\\\omega\,x_1-0\cdot z_1\\0\cdot y_1-0\cdot x_1\end{{bmatrix}}"
         r"=\begin{bmatrix}\omega\,y_1\\-\omega\,x_1\\0\end{bmatrix}")
    T.par("A point at rest in the old axes drifts backwards when it is seen from axes that turn forwards: that is the minus sign. The result:")
    T.eq(rf"\dot{{\mathbf{{r}}}}_1=C\,\dot{{\mathbf{{r}}}}_0-\omega\times{new}")
    Cv = C @ v0
    T.par("In numbers, first the turned velocity, then the drift, both in km/s:")
    rows, values = turn.symbolic(), {turn.name: angle}
    T.lines([rf"(C\,\dot{{\mathbf{{r}}}}_0)_{q}&={_row_numbers(rows[j], values, v0, 6)}" + ("" if _same(rows[j]) else f"={number(Cv[j])}") for j, q in enumerate(XYZ)])
    T.lines([rf"\omega\,y_1&={_paren(power(w, 6))}\cdot{_paren(number(r1[1], 3))}={number(w * r1[1])}",
             rf"-\omega\,x_1&=-{_paren(power(w, 6))}\cdot{_paren(number(r1[0], 3))}={number(-w * r1[0])}"])
    T.lines([rf"\dot{{x}}_1&={add(Cv[0], w * r1[1])}={number(v1[0])}\ \mathrm{{km/s}}",
             rf"\dot{{y}}_1&={add(Cv[1], -w * r1[0])}={number(v1[1])}\ \mathrm{{km/s}}",
             rf"\dot{{z}}_1&={number(v1[2])}\ \mathrm{{km/s}}"])
    return v1


def _six(T, C, w):
    T.head("Position and velocity in one matrix")
    T.par("The two results, one above the other:")
    T.eq(r"\begin{aligned}\mathbf{r}_1&=C\,\mathbf{r}_0+0\cdot\dot{\mathbf{r}}_0\\\dot{\mathbf{r}}_1&=-[\omega]_\times C\,\mathbf{r}_0+C\,\dot{\mathbf{r}}_0\end{aligned}"
         r"\quad\Rightarrow\quad\begin{bmatrix}\mathbf{r}_1\\\dot{\mathbf{r}}_1\end{bmatrix}=M\begin{bmatrix}\mathbf{r}_0\\\dot{\mathbf{r}}_0\end{bmatrix}\,,"
         r"\qquad M=\begin{bmatrix}C&0\\-[\omega]_\times C&C\end{bmatrix}")
    T.par(r"A small error $\delta\mathbf{X}_0$ of the state goes through the same matrix, $\delta\mathbf{X}_1=M\,\delta\mathbf{X}_0$. The covariance is the mean of "
          r"$\delta\mathbf{X}\,\delta\mathbf{X}^T$, and $M$ is not random, so it leaves the mean:")
    T.eq(r"P_1=\overline{M\,\delta\mathbf{X}_0\,(M\,\delta\mathbf{X}_0)^T}=M\,\overline{\delta\mathbf{X}_0\,\delta\mathbf{X}_0^T}\,M^T=M\,P_0\,M^T")


def _back(T, C, r0, r1, n, moving=False):
    T.head("Going back, and two checks")
    T.par(r"Element $jk$ of $C\,C^T$ is row $j$ of $C$ times row $k$ of $C$, the dot product of two of the new axes. That is $1$ for the same axis and $0$ for two "
          r"different ones, because the new axes are perpendicular unit vectors. So $C\,C^T=I$: the transpose is the inverse.")
    T.eq(rf"\mathbf{{r}}_{{{n}}}=C\,\mathbf{{r}}_0\quad\Rightarrow\quad C^T\mathbf{{r}}_{{{n}}}=C^TC\,\mathbf{{r}}_0=\mathbf{{r}}_0")
    d = digits_for(r0, r1)
    T.lines([rf"{XYZ[k]}_0&=C_{{1{k + 1}}}\,x_{{{n}}}+C_{{2{k + 1}}}\,y_{{{n}}}+C_{{3{k + 1}}}\,z_{{{n}}}={dot(C[:, k], r1, 6, d)}={number(C[:, k] @ r1, d)}" for k in range(3)])
    if moving:
        T.par(r"For the velocity, first bring the drift to the other side, then multiply by $C^T$:")
        T.eq(r"C\,\dot{\mathbf{r}}_0=\dot{\mathbf{r}}_1+\omega\times\mathbf{r}_1\quad\Rightarrow\quad\dot{\mathbf{r}}_0=C^T\left(\dot{\mathbf{r}}_1+\omega\times\mathbf{r}_1\right)")
    T.par("The length of the vector must be the same before and after:")
    T.lines([rf"|\mathbf{{r}}_0|&=\sqrt{{{_squares(r0, d)}}}={number(np.linalg.norm(r0), d)}",
             rf"|\mathbf{{r}}_{{{n}}}|&=\sqrt{{{_squares(r1, d)}}}={number(np.linalg.norm(r1), d)}"])
    T.par(rf"The matrix itself: the largest element of $C\,C^T-I$ is ${power(np.abs(C @ C.T - np.eye(3)).max())}$, and $\det C={np.linalg.det(C):.12f}$. "
          "The determinant is the volume of the cube built on the three rows: $+1$ for right-handed axes, $-1$ if one axis is mirrored.")


def _squares(v, d):
    return "+".join(rf"{_paren(number(q, d))}^2" for q in v)


def _one_rotation(T, C):
    axis, angle = R.axis_angle(C)
    q = R.quaternion(C)
    T.head("The same matrix as one rotation")
    T.par(r"Euler's theorem: several turns, one after the other, have the same effect as one turn, by an angle $\Phi$ about an axis $\hat{\mathbf{e}}$. "
          r"With axes whose third one is $\hat{\mathbf{e}}$, the matrix would be $R_3(\Phi)$, and the sum of its diagonal is $\cos\Phi+\cos\Phi+1$. This sum, the trace, does "
          r"not depend on the axes: with a rotation $S$ to other axes, $\mathrm{trace}(S\,C\,S^T)=\mathrm{trace}(C\,S^TS)=\mathrm{trace}\,C$. So")
    tr = float(np.trace(C))
    T.lines([r"\mathrm{trace}\,C&=1+2\,\cos\Phi",
             rf"\cos\Phi&=\frac{{\mathrm{{trace}}\,C-1}}{{2}}=\frac{{{add(*np.diag(C))}-1}}{{2}}={number((tr - 1) / 2)}",
             rf"\Phi&={number(np.degrees(angle), 4)}^\circ"])
    s = np.sin(angle)
    if s > 1e-6:
        T.par(r"The axis is in the differences across the diagonal. For $R_3(\Phi)$ the only one is $C_{12}-C_{21}=\sin\Phi-(-\sin\Phi)=2\,\sin\Phi$, and it belongs to the "
              r"third axis. In any axes:")
        d = [C[1, 2] - C[2, 1], C[2, 0] - C[0, 2], C[0, 1] - C[1, 0]]
        T.eq(r"\hat{\mathbf{e}}=\frac{1}{2\,\sin\Phi}\begin{bmatrix}C_{23}-C_{32}\\C_{31}-C_{13}\\C_{12}-C_{21}\end{bmatrix}"
             rf"=\frac{{1}}{{2\cdot{number(s)}}}{numbers(d)}={numbers(axis)}")
        T.par(r"The axis is not moved by the turn, $C\,\hat{\mathbf{e}}=\hat{\mathbf{e}}$, so it has the same components in the old and in the new axes.")
    else:
        T.par(r"Here $\sin\Phi=0$" + (": the matrix is the identity, and there is no axis to find." if angle < 1 else
                                     rf". The matrix is then $2\,\hat{{\mathbf{{e}}}}\,\hat{{\mathbf{{e}}}}^T-I$, and its diagonal gives the squares of the components of $\hat{{\mathbf{{e}}}}$, the other elements their signs: $\hat{{\mathbf{{e}}}}=({listed(axis)})$."))
    T.par(r"A quaternion stores the same turn with four numbers, the scalar part first:")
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
    T.par(f"From <b>{case.names[0]}</b> to <b>{case.names[1]}</b>. The vector stays where it is; the axes turn.")
    at = len(T.out)
    _idea(T)
    r0, v0 = vector, velocity
    if case.key == "em_se":
        r0, v0 = _circular_before(T, vector, velocity)
    unit = {"LU": "km"}.get(case.unit, case.unit)
    if n > 1:
        T.par(rf"The matrix is built from {('', '', 'two', 'three')[n]} simple turns. An index counts them: $\mathbf{{r}}_0$ has the old components and "
              rf"$\mathbf{{r}}_{{{n}}}$ the new ones.")
    T.par(rf"The vector of this page: $\mathbf{{r}}_0=({listed(r0, digits_for(r0))})$" + (rf"$\ \mathrm{{{unit}}}$." if unit else "."))
    r, seen = r0, {}
    for k, (turn, a) in enumerate(zip(sequence.turns, angles)):
        T.head(f"Turn {k + 1}: ${turn.tex()}$" if n > 1 else f"The turn ${turn.tex()}$")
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
    T.par("One matrix takes the old components to the new ones. Its rows are the new axes, written in the old ones:")
    T.eq(rf"\mathbf{{r}}_{{{n}}}=C\,\mathbf{{r}}_0\,,\qquad C={sequence.product_tex()}")
    T.eq(rf"C={R.matrix_tex([[R.tex(p) for p in row] for row in sequence.expressions()])}")
    d = digits_for(r0, r)
    T.par("With the angles and the vector on the left:")
    T.eq(rf"\mathbf{{r}}_{{{n}}}={numbers(C)}{numbers(r0, d)}={numbers(r, d)}" + (rf"\ \mathrm{{{unit}}}" if unit else ""))
    if rate is not None:
        T.par("These axes turn, so a point at rest in the old ones seems to drift. The velocity gets one more term:")
        T.eq(rf"\dot{{\mathbf{{r}}}}_1=C\,\dot{{\mathbf{{r}}}}_0-\omega\times\mathbf{{r}}_1={numbers(C @ v0 - np.cross([0, 0, rate], r))}\ \mathrm{{km/s}}")
    return T.out


def _antenna(T, r):
    n = float(np.linalg.norm(r))
    T.head("Where the antenna points", False)
    T.par(r"The elevation is the angle above the horizontal plane of $E$ and $N$, so $U$ is the side opposite to it in a right triangle with the hypotenuse $|\mathbf{r}|$. "
          "The azimuth lies in the horizontal plane and is counted from north towards east:")
    T.lines([rf"\sin(\mathrm{{elevation}})&=\frac{{U}}{{|\mathbf{{r}}|}}=\frac{{{number(r[2], 3)}}}{{{number(n, 3)}}}={number(r[2] / n)}\quad\Rightarrow\quad"
             rf"\mathrm{{elevation}}={number(np.degrees(np.arcsin(r[2] / n)), 3)}^\circ",
             rf"\tan(\mathrm{{azimuth}})&=\frac{{E}}{{N}}=\frac{{{number(r[0], 3)}}}{{{number(r[1], 3)}}}\quad\Rightarrow\quad"
             rf"\mathrm{{azimuth}}={number(np.degrees(np.arctan2(r[0], r[1])) % 360, 3)}^\circ"])
    T.par("The signs of $E$ and $N$ decide the quadrant, which the function atan2 does.")


def _lock(T, sequence, angles):
    a, b, c = (t.axis for t in sequence.turns)
    same = a == c
    near = abs(np.sin(angles[1])) if same else abs(np.cos(angles[1]))
    T.head("When three angles are too many")
    if same:
        T.par(rf"For $\beta=0$ the second turn does nothing, $R_{b}(0)=I$. The two others are then turns about the same axis, and their angles add:")
        T.eq(rf"C=R_{c}(\gamma)\,I\,R_{a}(\alpha)=R_{a}(\alpha+\gamma)")
        T.par(r"The matrix holds only the sum $\alpha+\gamma$. Every pair with the same sum gives the same axes. For $\beta=180^\circ$ it is the difference.")
    else:
        T.par(rf"For $\beta=\pm90^\circ$ the second turn brings the first axis into the line of the third. The first and the last turn are then made about the same line, and the "
              r"matrix holds only the sum or the difference of $\alpha$ and $\gamma$.")
    f = r"\sin" if same else r"\cos"
    T.par((rf"<b>That is the case now</b>, ${f}\beta=0$." if near < 1e-3 else
           rf"Now $|{f}\beta|={near:.4f}$. Close to zero, a tiny change of attitude needs a large change of $\alpha$ and $\gamma$.") + " This is called gimbal lock.")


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
    T.head("The origin: from the Earth to the barycentre")
    T.par(r"The synodic frame has its origin at the barycentre $\mathbf{b}$, the point for which $m_1(\mathbf{r}_E-\mathbf{b})+m_2(\mathbf{r}_M-\mathbf{b})=0$. Solve for $\mathbf{b}$:")
    T.eq(r"(m_1+m_2)\,\mathbf{b}=m_1\,\mathbf{r}_E+m_2\,\mathbf{r}_M\quad\Rightarrow\quad\mathbf{b}=\frac{m_1\,\mathbf{r}_E+m_2\,\mathbf{r}_M}{m_1+m_2}")
    T.par(r"So far the Earth was the origin, $\mathbf{r}_E=0$, and in the turned axes the Moon is on the $x$-axis, $\mathbf{r}_M=(L,0,0)$. With the mass ratio $\mu$:")
    T.eq(rf"\mu=\frac{{m_2}}{{m_1+m_2}}={number(mu, 9)}\,,\qquad\mathbf{{b}}=\begin{{bmatrix}}\mu\,L\\0\\0\end{{bmatrix}}=\begin{{bmatrix}}{number(mu, 9)}\cdot{number(L, 3)}\\0\\0\end{{bmatrix}}"
         rf"={numbers([mu * L, 0, 0], 3)}\ \mathrm{{km}}")
    T.eq(rf"\mathbf{{q}}=\mathbf{{r}}_1-\mathbf{{b}}={numbers(r, 3)}-{numbers([mu * L, 0, 0], 3)}={numbers(q, 3)}\ \mathrm{{km}}")
    T.par(r"The barycentre rests in the turning axes, so $\dot{\mathbf{b}}=0$ there and the velocity stays the same, $\dot{\mathbf{q}}=\dot{\mathbf{r}}_1$.")
    T.head("The units of the three-body problem", False)
    T.par(rf"The unit of length is the distance $\mathrm{{LU}}=L={number(L, 3)}$ km. The unit of time is $\mathrm{{TU}}=1/n={number(1 / n, 3)}$ s, in which the frame turns by one "
          r"radian. Positions are divided by $L$:")
    T.eq(rf"\xi=\frac{{\mathbf{{q}}}}{{L}}=\frac{{1}}{{{number(L, 3)}}}{numbers(q, 3)}={numbers(x, 9)}\ \mathrm{{LU}}")
    T.par(r"With the time $\tau=n\,t$, the chain rule gives $\frac{d}{d\tau}=\frac{dt}{d\tau}\frac{d}{dt}=\frac{1}{n}\frac{d}{dt}$, and the velocity is")
    T.eq(rf"\xi'=\frac{{d\xi}}{{d\tau}}=\frac{{1}}{{n}}\,\frac{{\dot{{\mathbf{{q}}}}}}{{L}}=\frac{{\dot{{\mathbf{{q}}}}}}{{n\,L}}\,,\qquad n\,L=\frac{{{number(L, 3)}}}{{{number(1 / n, 3)}}}={number(n * L, 9)}\ \mathrm{{km/s}}")
    T.eq(rf"\xi'=\frac{{1}}{{{number(n * L, 9)}}}{numbers(v)}={numbers(xp, 9)}\ \mathrm{{LU/TU}}")
    T.par("These six numbers are the state that the page Periodic orbits works with. All steps in one formula:")
    T.eq(r"\xi=\frac{C\,\mathbf{r}_0}{L}-\begin{bmatrix}\mu\\0\\0\end{bmatrix}\,,\qquad\xi'=\frac{C\,\dot{\mathbf{r}}_0-\omega\times C\,\mathbf{r}_0}{n\,L}")
    T.head("Check: the Earth and the Moon stand still")
    T.par(r"The Earth has $\mathbf{r}_0=0$ and $\dot{\mathbf{r}}_0=0$, so $\xi=(-\mu,0,0)$ and $\xi'=0$. The Moon moves on a circle:")
    T.lines([r"\mathbf{r}_0&=L\,(\cos\theta,\ \sin\theta,\ 0)\quad\Rightarrow\quad C\,\mathbf{r}_0=(L\,\cos^2\theta+L\,\sin^2\theta,\ {-L\,\sin\theta\,\cos\theta}+L\,\cos\theta\,\sin\theta,\ 0)=(L,0,0)",
             r"\dot{\mathbf{r}}_0&=n\,L\,(-\sin\theta,\ \cos\theta,\ 0)\quad\Rightarrow\quad C\,\dot{\mathbf{r}}_0=(0,\ n\,L,\ 0)\,,\qquad\omega\times C\,\mathbf{r}_0=(0,\ n\,L,\ 0)"])
    T.par(r"The two velocities cancel: $\xi=(1-\mu,0,0)$ and $\xi'=0$.")


def _circular_before(T, x, xp):
    """From the units of the Earth–Moon problem to km and km/s."""
    k = _circular()
    T.head("The two frames")
    T.par("Both are synodic frames of a circular three-body problem. They differ in the origin, the direction of the axes, the rate at which they turn and the units:")
    T.lines([rf"L_\mathrm{{EM}}&={number(k.l1, 3)}\ \mathrm{{km}}\,,\qquad T_\mathrm{{EM}}=1/n_\mathrm{{EM}}={number(k.t1, 3)}\ \mathrm{{s}}",
             rf"L_\mathrm{{SE}}&={number(k.l2, 3)}\ \mathrm{{km}}\,,\qquad T_\mathrm{{SE}}=1/n_\mathrm{{SE}}={number(k.t2, 3)}\ \mathrm{{s}}\,,\qquad\mu_\mathrm{{SE}}={power(k.mu2, 9)}"])
    T.par(r"What they have in common is one point, the barycentre $B$ of the Earth and the Moon. It is the origin of the first frame and the second body of the second one, at "
          r"$X=1-\mu_\mathrm{SE}$. All vectors below start at $B$ until the last step.")
    T.head("From the units of the first frame to kilometres")
    T.par(r"A position in units of $L_\mathrm{EM}$ becomes a length when it is multiplied by $L_\mathrm{EM}$. For the velocity, $\xi'=d\xi/d\tau$ with $\tau=t/T_\mathrm{EM}$, so")
    T.eq(r"\mathbf{r}_0=L_\mathrm{EM}\,\xi\,,\qquad\dot{\mathbf{r}}_0=L_\mathrm{EM}\,\frac{d\xi}{d\tau}\,\frac{d\tau}{dt}=\frac{L_\mathrm{EM}}{T_\mathrm{EM}}\,\xi'")
    r, s = k.l1 * x, k.l1 / k.t1
    T.eq(rf"\mathbf{{r}}_0={number(k.l1, 3)}\cdot{numbers(x, 9)}={numbers(r, 3)}\ \mathrm{{km}}")
    T.eq(rf"\dot{{\mathbf{{r}}}}_0=\frac{{{number(k.l1, 3)}}}{{{number(k.t1, 3)}}}\cdot{numbers(xp, 9)}={number(s, 9)}\cdot{numbers(xp, 9)}={numbers(s * xp)}\ \mathrm{{km/s}}")
    T.head("The angle between the two frames")
    T.par(r"$\theta$ is the angle from the $X$-axis of the second frame (away from the Sun) to the $x$-axis of the first (from the Earth to the Moon). $\theta=0$ is full Moon and "
          r"$\theta=180^\circ$ is new Moon. Seen from inertial axes the first frame turns at $n_\mathrm{EM}$ and the second at $n_\mathrm{SE}$, so")
    rate = 1 / k.t1 - 1 / k.t2
    T.eq(rf"\dot{{\theta}}=n_\mathrm{{EM}}-n_\mathrm{{SE}}=\frac{{1}}{{{number(k.t1, 3)}}}-\frac{{1}}{{{number(k.t2, 3)}}}={power(rate, 9)}\ \mathrm{{rad/s}}")
    T.par(rf"One turn of $\theta$ takes $2\pi/\dot{{\theta}}={number(2 * np.pi / rate / 86400, 2)}$ days, the time from one full Moon to the next in this model (29.53 days for the real Moon, whose "
          r"period is a little shorter than that of a circle with $L_\mathrm{EM}$ and these masses). "
          r"To go from the first frame to the second, the axes turn back by $\theta$, that is by $-\theta$.")
    return r, s * xp


def _second_frame(T, r, v, theta):
    k = _circular()
    X, Xp = r / k.l2 + [1 - k.mu2, 0, 0], v * k.t2 / k.l2
    T.head("The origin and the units of the second frame", False)
    T.par(r"Divide by the new unit of length, then add the place of $B$ on the $X$-axis:")
    T.eq(rf"\mathbf{{X}}=\frac{{\mathbf{{r}}_1}}{{L_\mathrm{{SE}}}}+\begin{{bmatrix}}1-\mu_\mathrm{{SE}}\\0\\0\end{{bmatrix}}={numbers(r / k.l2, 9)}+{numbers([1 - k.mu2, 0, 0], 9)}={numbers(X, 9)}\ \mathrm{{LU_{{SE}}}}")
    T.par(r"$B$ rests in the second frame, so the shift adds nothing to the velocity. With $\tau_\mathrm{SE}=t/T_\mathrm{SE}$:")
    T.eq(rf"\mathbf{{X}}'=\frac{{T_\mathrm{{SE}}}}{{L_\mathrm{{SE}}}}\,\dot{{\mathbf{{r}}}}_1=\frac{{{number(k.t2, 3)}}}{{{number(k.l2, 3)}}}\cdot{numbers(v)}={numbers(Xp, 9)}\ \mathrm{{LU_{{SE}}/TU_{{SE}}}}")
    T.head("All steps in one formula")
    T.par(r"Put $\mathbf{r}_0=L_\mathrm{EM}\,\xi$, $\dot{\mathbf{r}}_0=(L_\mathrm{EM}/T_\mathrm{EM})\,\xi'$ and $\omega=-(n_\mathrm{EM}-n_\mathrm{SE})\,\hat{\mathbf{z}}$ into the results above, with the ratios")
    T.eq(rf"k=\frac{{L_\mathrm{{EM}}}}{{L_\mathrm{{SE}}}}={number(k.k, 9)}\,,\qquad g=\frac{{T_\mathrm{{SE}}}}{{T_\mathrm{{EM}}}}={number(k.g, 9)}")
    T.par(r"and note that $(n_\mathrm{EM}-n_\mathrm{SE})\,T_\mathrm{SE}=T_\mathrm{SE}/T_\mathrm{EM}-1=g-1$:")
    T.lines([r"\mathbf{X}&=k\,R_3(-\theta)\,\xi+(1-\mu_\mathrm{SE},\,0,\,0)",
             r"\mathbf{X}'&=k\left[g\,R_3(-\theta)\,\xi'+(g-1)\,\hat{\mathbf{z}}\times R_3(-\theta)\,\xi\right]"])
    T.par("and solved for the other direction, Sun–Earth to Earth–Moon:")
    T.lines([r"\mathbf{p}&=\frac{1}{k}\left[\mathbf{X}-(1-\mu_\mathrm{SE},\,0,\,0)\right]\,,\qquad\xi=R_3(\theta)\,\mathbf{p}",
             r"\xi'&=\frac{1}{g}\,R_3(\theta)\left[\frac{1}{k}\,\mathbf{X}'-(g-1)\,\hat{\mathbf{z}}\times\mathbf{p}\right]"])
    back = k.back(np.r_[X, Xp], theta)
    T.par(rf"With the numbers above this gives $\xi=({listed(back[:3], 6)})$ and $\xi'=({listed(back[3:], 6)})$, the state it started from.")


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
    T.par(rf"The ephemeris (JPL DE440) gives the position ${RR}$ and the velocity ${VV}$ of {p2} relative to {p1}, in {axes} axes. The acceleration ${AA}$ is the change of the "
          rf"velocity from one minute before to one minute after, divided by 120&nbsp;s:")
    T.eq(rf"{RR}={numbers(a.R, 3)}\ \mathrm{{km}}\,,\quad {VV}={numbers(a.V, 9)}\ \frac{{\mathrm{{km}}}}{{\mathrm{{s}}}}\,,\quad {AA}={numbers(a.A / 10.0**e, 6)}\ 10^{{{e}}}\,\frac{{\mathrm{{km}}}}{{\mathrm{{s}}^2}}")
    if again:
        T.par(rf"The axes follow as before: $\hat{{\mathbf{{x}}}}$ from {p1} to {p2}, $\hat{{\mathbf{{z}}}}$ along $\mathbf{{R}}\times\mathbf{{V}}$ and $\hat{{\mathbf{{y}}}}=\hat{{\mathbf{{z}}}}\times\hat{{\mathbf{{x}}}}$.")
    else:
        T.par(rf"<b>The x-axis</b> points from {p1} to {p2}. A vector divided by its length has the length 1:")
    T.eq(rf"{L}=|{RR}|=\sqrt{{{_squares(a.R, 3)}}}={number(a.L, 3)}\ \mathrm{{km}}\,,\qquad {x}=\frac{{{RR}}}{{{L}}}={numbers(a.C[0], 9)}")
    if not again:
        T.par(r"<b>The z-axis</b> is perpendicular to the plane of the motion. The cross product of position and velocity is perpendicular to both:")
        T.eq(rf"\mathbf{{h}}={RR}\times{VV}=\begin{{bmatrix}}R_yV_z-R_zV_y\\R_zV_x-R_xV_z\\R_xV_y-R_yV_x\end{{bmatrix}}={numbers(a.h_vec, 3)}\ \frac{{\mathrm{{km}}^2}}{{\mathrm{{s}}}}")
        T.eq(rf"{h}=|\mathbf{{h}}|={number(a.h, 3)}\ \frac{{\mathrm{{km}}^2}}{{\mathrm{{s}}}}\,,\qquad {z}=\frac{{\mathbf{{h}}}}{{{h}}}={numbers(a.C[2], 9)}")
        T.par("<b>The y-axis</b> completes the right-handed set, so it is the cross product of the other two. It lies in the plane of the motion, on the side to which "
              f"{p2} moves:")
        T.eq(rf"{y}={z}\times{x}=\begin{{bmatrix}}z_y\,x_z-z_z\,x_y\\z_z\,x_x-z_x\,x_z\\z_x\,x_y-z_y\,x_x\end{{bmatrix}}={numbers(a.C[1], 9)}")
        T.par("A component along a new axis is the dot product with it. So the three unit vectors are the rows of the matrix:")
    else:
        T.eq(rf"\mathbf{{h}}={RR}\times{VV}={numbers(a.h_vec, 3)}\,,\quad {h}={number(a.h, 3)}\ \frac{{\mathrm{{km}}^2}}{{\mathrm{{s}}}}\,,\quad {z}={numbers(a.C[2], 9)}\,,\quad {y}={numbers(a.C[1], 9)}")
    T.eq(rf"{s('C')}=\begin{{bmatrix}}{x}^T\\{y}^T\\{z}^T\end{{bmatrix}}={numbers(a.C, 9)}")
    days = 2 * np.pi / a.omega[2] / 86400
    Az = float(a.A @ a.C[2])
    if not again:
        second = T.head("How fast the distance changes and the axes turn")
        T.par(rf"<b>The distance.</b> Differentiate ${L}^2={RR}\cdot{RR}$ on both sides, $2{L}\dot{{L}}=2\,{RR}\cdot{VV}$, and divide by $2{L}$:")
        T.eq(rf"\dot{{L}}=\frac{{{RR}\cdot{VV}}}{{{L}}}={x}\cdot{VV}={dot(a.C[0], a.V, 6, 6)}={number(a.Ldot, 9)}\ \mathrm{{km/s}}")
        T.par(rf"<b>The x-axis.</b> The product rule on $\mathbf{{R}}=L\,\hat{{\mathbf{{x}}}}$ gives $\mathbf{{V}}=\dot{{L}}\,\hat{{\mathbf{{x}}}}+L\,\dot{{\hat{{\mathbf{{x}}}}}}$. A unit vector can only turn: from "
              r"$\hat{\mathbf{x}}\cdot\hat{\mathbf{x}}=1$ follows $\hat{\mathbf{x}}\cdot\dot{\hat{\mathbf{x}}}=0$. And $\mathbf{V}$ lies in the plane of the motion, so there is no part along "
              r"$\hat{\mathbf{z}}$ either. What is left is a part along $\hat{\mathbf{y}}$. Call its size $\omega_z$ and put it into $\mathbf{h}$, with $\hat{\mathbf{x}}\times\hat{\mathbf{x}}=0$ and "
              r"$\hat{\mathbf{x}}\times\hat{\mathbf{y}}=\hat{\mathbf{z}}$:")
        T.lines([r"\dot{\hat{\mathbf{x}}}&=\omega_z\,\hat{\mathbf{y}}",
                 r"\mathbf{h}&=\mathbf{R}\times\mathbf{V}=L\,\hat{\mathbf{x}}\times(\dot{L}\,\hat{\mathbf{x}}+L\,\omega_z\,\hat{\mathbf{y}})=L^2\,\omega_z\,\hat{\mathbf{z}}\quad\Rightarrow\quad\omega_z=\frac{h}{L^2}"])
        T.par(r"<b>The z-axis.</b> It turns when the plane of the motion turns. Differentiate $\mathbf{h}$; the first product is zero, because $\mathbf{V}$ is parallel to itself:")
        T.eq(r"\dot{\mathbf{h}}=\mathbf{V}\times\mathbf{V}+\mathbf{R}\times\mathbf{A}=L\,\hat{\mathbf{x}}\times(A_x\hat{\mathbf{x}}+A_y\hat{\mathbf{y}}+A_z\hat{\mathbf{z}})=L\,A_y\,\hat{\mathbf{z}}-L\,A_z\,\hat{\mathbf{y}}")
        T.par(r"From $\mathbf{h}=h\,\hat{\mathbf{z}}$ the same derivative is $\dot{h}\,\hat{\mathbf{z}}+h\,\dot{\hat{\mathbf{z}}}$. The part along $\hat{\mathbf{z}}$ changes the length $h$, the other one turns the axis:")
        T.eq(r"\dot{\hat{\mathbf{z}}}=-\frac{L\,A_z}{h}\,\hat{\mathbf{y}}")
        T.par(r"<b>The angular velocity.</b> Axes that turn at $\omega=\omega_x\hat{\mathbf{x}}+\omega_y\hat{\mathbf{y}}+\omega_z\hat{\mathbf{z}}$ carry every unit vector $\hat{\mathbf{e}}$ along at "
              r"$\omega\times\hat{\mathbf{e}}$. Compare with the two results above:")
        T.lines([r"\omega\times\hat{\mathbf{x}}&=\omega_z\,\hat{\mathbf{y}}-\omega_y\,\hat{\mathbf{z}}=\frac{h}{L^2}\,\hat{\mathbf{y}}\quad\Rightarrow\quad\omega_z=\frac{h}{L^2}\,,\ \ \omega_y=0",
                 r"\omega\times\hat{\mathbf{z}}&=\omega_y\,\hat{\mathbf{x}}-\omega_x\,\hat{\mathbf{y}}=-\frac{L\,A_z}{h}\,\hat{\mathbf{y}}\quad\Rightarrow\quad\omega_x=\frac{L\,A_z}{h}"])
        T.par("In numbers:")
    else:
        second = first
        T.par(r"The rates, with the formulas derived for the first frame:")
        T.eq(rf"\dot{{L}}={x}\cdot{VV}={dot(a.C[0], a.V, 6, 6)}={number(a.Ldot, 9)}\ \mathrm{{km/s}}")
    T.lines([rf"\omega_z&=\frac{{{number(a.h, 3)}}}{{({number(a.L, 3)})^2}}={power(a.omega[2], 9)}\ \mathrm{{rad/s}}",
             rf"A_z&={AA}\cdot{z}={power(Az, 6)}\ \mathrm{{km/s^2}}",
             rf"\omega_x&=\frac{{{number(a.L, 3)}\cdot{_paren(power(Az, 6))}}}{{{number(a.h, 3)}}}={power(a.omega[0], 6)}\ \mathrm{{rad/s}}"])
    T.par(rf"At this rate one turn takes ${number(days, 2)}$ days. $\omega_x$ is the slow tilt of the plane of the motion, "
          + (r"here zero to all digits shown." if abs(a.omega[0]) < 1e-14 * a.omega[2] else rf"${power(abs(a.omega[0] / a.omega[2]))}$ of $\omega_z$.")
          + ("" if again else r" In the circular problem $\omega_x=0$, $\dot{L}=0$ and $\omega_z$ is constant."))
    if not again:
        T.par(r"<b>The matrix.</b> Its rows are the unit vectors, so the rows of $\dot{C}$ are their rates, with $\dot{\hat{\mathbf{y}}}=\omega\times\hat{\mathbf{y}}=\omega_x\hat{\mathbf{z}}-\omega_z\hat{\mathbf{x}}$:")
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
    T.par(rf"The origin of the synodic frame is the barycentre $\mathbf{{b}}$ of the two bodies, the point for which $m_1(\mathbf{{r}}_1-\mathbf{{b}})+m_2(\mathbf{{r}}_2-\mathbf{{b}})=0$. "
          rf"Solve for $\mathbf{{b}}$ and put in $\mathbf{{r}}_2=\mathbf{{r}}_1+{RR}$:")
    T.eq(rf"\mathbf{{b}}=\frac{{m_1\mathbf{{r}}_1+m_2\mathbf{{r}}_2}}{{m_1+m_2}}=\mathbf{{r}}_1+\frac{{m_2}}{{m_1+m_2}}\,{RR}=\mathbf{{r}}_1+{mu}\,{RR}\,,\qquad\dot{{\mathbf{{b}}}}=\dot{{\mathbf{{r}}}}_1+{mu}\,{VV}")
    _mass_ratio(T, f, a, tag)
    at_centre = not np.any(first)
    T.par(rf"Here $\mathbf{{r}}_1=0$, because {p1} is the origin of the inertial axes." if at_centre else
          rf"$\mathbf{{r}}_1$ is the place of {p1} seen from {BODY[centre]}, also from the ephemeris.")
    mR, mV = a.mu * a.R, a.mu * a.V
    rho, rhod = _sub(r"\rho", tag), _sub(r"\dot{\rho}", tag)
    if sign < 0:
        T.par("The position and the velocity relative to the barycentre, component by component:")
        T.lines([rf"{rho}&=\mathbf{{r}}-\mathbf{{r}}_1-{mu}\,{RR}"] + [rf"{rho.replace('rho', 'rho')}\,[{q}]&={add(r[j], *([] if at_centre else [-first[j]]), -mR[j], digits=3)}={number(new_r[j], 3)}\ \mathrm{{km}}"
                                                                    for j, q in enumerate(XYZ)])
        T.lines([rf"{rhod}&=\dot{{\mathbf{{r}}}}-\dot{{\mathbf{{r}}}}_1-{mu}\,{VV}"] + [rf"{rhod}\,[{q}]&={add(v[j], *([] if at_centre else [-first[3 + j]]), -mV[j], digits=9)}={number(new_v[j], 9)}\ \mathrm{{km/s}}"
                                                                                      for j, q in enumerate(XYZ)])
    else:
        T.par(f"Add the barycentre to get the position and the velocity relative to {BODY[centre]}, component by component:")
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
    T.head(f"The origin: from {BODY[c.centre]} to the barycentre")
    _barycentre(T, f, a, c.first_b, c.centre, tag, -1, c.x[:3], c.x[3:], r, v, "rho")
    T.head("Along the synodic axes")
    T.par("The components along the new axes are the dot products with the rows of the matrix:")
    T.eq(rf"\mathbf{{q}}={C}\,{rho}")
    T.lines([rf"q_{XYZ[j]}&={dot(a.C[j], r, 9, 3)}={number(q[j], 3)}\ \mathrm{{km}}" for j in range(3)])
    T.par(rf"For the velocity use the product rule and $\dot{{C}}=-[\omega]_\times C$ from above:")
    T.eq(rf"\dot{{\mathbf{{q}}}}={C}\,{rhod}+\dot{{C}}\,{rho}={C}\,{rhod}-[\omega]_\times {C}\,{rho}={C}\,{rhod}-\omega\times\mathbf{{q}}")
    Cv = a.C @ v
    T.lines([rf"({C}\,{rhod})_{XYZ[j]}&={dot(a.C[j], v, 9, 9)}={number(Cv[j], 9)}\ \mathrm{{km/s}}" for j in range(3)])
    _spin_numbers(T, a.omega, q, r"\mathbf{q}")
    T.eq(rf"\dot{{\mathbf{{q}}}}={numbers(Cv, 9)}-{_cross(a.omega, q, 9)}={numbers(qd, 9)}\ \mathrm{{km/s}}")
    T.head("The units of the synodic frame")
    T.par(rf"The unit of length is the distance of this moment, $\mathrm{{LU}}={L}={number(a.L, 3)}$ km, and the unit of time is $\mathrm{{TU}}=1/\omega_z={number(a.tu, 3)}$ s:")
    T.eq(rf"\xi=\frac{{\mathbf{{q}}}}{{{L}}}=\frac{{1}}{{{number(a.L, 3)}}}{numbers(q, 3)}={numbers(x, 9)}\ \mathrm{{LU}}")
    T.par(rf"The unit of length changes with time, so $\xi$ needs the quotient rule. With $d\tau=\omega_z\,dt$ the derivative with respect to $\tau$ is that with respect to $t$, divided by $\omega_z$:")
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
    T.head(f"Out of the units of the frame {f.name}")
    T.par(rf"The unit of length is the distance of this moment, $\mathrm{{LU}}={L}={number(a.L, 3)}$ km, and the unit of time is $\mathrm{{TU}}=1/\omega_z={number(a.tu, 3)}$ s:")
    T.eq(rf"\mathbf{{q}}={L}\,\xi={number(a.L, 3)}\cdot{numbers(x, 9)}={numbers(q, 3)}\ \mathrm{{km}}")
    T.par(rf"The product rule gives the velocity, because ${L}$ changes with time too. With $d\tau=\omega_z\,dt$ the derivative $d\xi/dt$ is $\omega_z\,\xi'$:")
    T.eq(rf"\dot{{\mathbf{{q}}}}={L}\,\frac{{d\xi}}{{dt}}+\dot{{L}}\,\xi=\omega_z\,{L}\,\xi'+\dot{{L}}\,\xi")
    speed = a.omega[2] * a.L
    T.eq(rf"\dot{{\mathbf{{q}}}}={number(speed, 9)}\cdot{numbers(xp, 9)}+{_paren(number(a.Ldot, 9))}\cdot{numbers(x, 9)}={numbers(qd, 9)}\ \mathrm{{km/s}}")
    T.head("Back to inertial axes")
    T.par(rf"The rows of ${C}$ are perpendicular unit vectors, so ${C}\,{C}^T=I$ and the transpose undoes the turn. ${C}^T$ has the synodic axes as columns:")
    T.eq(rf"\mathbf{{q}}={C}\,{rho}\quad\Rightarrow\quad {rho}={C}^T\mathbf{{q}}")
    T.lines([rf"{rho}\,[{XYZ[j]}]&={dot(a.C[:, j], q, 9, 3)}={number(r[j], 3)}\ \mathrm{{km}}" for j in range(3)])
    T.par(r"For the velocity, differentiate $\mathbf{q}=C\,\rho$ with $\dot{C}=-[\omega]_\times C$ from above, bring the second term to the other side and multiply by $C^T$:")
    T.eq(rf"\dot{{\mathbf{{q}}}}={C}\,{rhod}+\dot{{C}}\,{rho}={C}\,{rhod}-\omega\times\mathbf{{q}}\quad\Rightarrow\quad {rhod}={C}^T\left(\dot{{\mathbf{{q}}}}+\omega\times\mathbf{{q}}\right)")
    _spin_numbers(T, a.omega, q, r"\mathbf{q}")
    total = qd + np.cross(a.omega, q)
    T.eq(rf"\dot{{\mathbf{{q}}}}+\omega\times\mathbf{{q}}={numbers(qd, 9)}+{_cross(a.omega, q, 9)}={numbers(total, 9)}\ \mathrm{{km/s}}")
    T.lines([rf"{rhod}\,[{XYZ[j]}]&={dot(a.C[:, j], total, 9, 9)}={number(v[j], 9)}\ \mathrm{{km/s}}" for j in range(3)])
    T.head(f"The origin: from the barycentre to {BODY[c.centre]}")
    _barycentre(T, f, a, c.first_a, c.centre, tag, 1, r, v, c.x[:3], c.x[3:], "rho")


def _angles_of(T, C, turned):
    """The matrix as the three turns of the picture."""
    p, i, u, lock = R.euler_angles(C, "313")
    T.eq(rf"C_{{33}}=\cos i={number(C[2, 2], 9)}\quad\Rightarrow\quad i={number(np.degrees(i), 4)}^\circ")
    if lock:
        T.par(rf"The two $z$-axes are parallel. One turn about them is enough, by ${number(np.degrees(p) % 360, 4)}^\circ$.")
        return
    T.eq(rf"\tan\Omega=\frac{{C_{{31}}}}{{-C_{{32}}}}=\frac{{{number(C[2, 0], 9)}}}{{{number(-C[2, 1], 9)}}}\ \Rightarrow\ \Omega={number(np.degrees(p) % 360, 4)}^\circ\,,\qquad"
         rf"\tan u=\frac{{C_{{13}}}}{{C_{{23}}}}=\frac{{{number(C[0, 2], 9)}}}{{{number(C[1, 2], 9)}}}\ \Rightarrow\ u={number(np.degrees(u) % 360, 4)}^\circ")
    T.par(turned + r" $\Omega$ leads to the line in which the two planes meet, $i$ is the angle between the planes, and $u$ leads from that line to the new $x$-axis. The tab "
          "<b>Angles from a matrix</b> derives these formulas.")


def _standing(T, f, tag):
    p1, p2 = (BODY[q] for q in f.pair)
    mu = _sub(r"\mu", tag)
    T.head("Check: " + " and ".join(p1_p2 for p1_p2 in (p1, p2)) + " stand still")
    T.par(rf"Seen from the origin of the synodic frame, {p2} is at $\rho=\mathbf{{R}}-{mu}\mathbf{{R}}=(1-{mu})\,\mathbf{{R}}$ and {p1} at $\rho=-{mu}\,\mathbf{{R}}$. Write $s$ for either factor. "
          r"From $\mathbf{R}=L\,\hat{\mathbf{x}}$ and $\mathbf{V}=\dot{L}\,\hat{\mathbf{x}}+L\,\omega_z\,\hat{\mathbf{y}}$:")
    T.lines([r"\mathbf{q}&=C\,s\,\mathbf{R}=s\,(L,\,0,\,0)\quad\Rightarrow\quad\xi=(s,\,0,\,0)",
             r"\dot{\mathbf{q}}&=C\,s\,\mathbf{V}-\omega\times\mathbf{q}=s\,(\dot{L},\,\omega_z L,\,0)-s\,(0,\,\omega_z L,\,0)=s\,(\dot{L},\,0,\,0)",
             r"\xi'&=\frac{\dot{\mathbf{q}}-\dot{L}\,\xi}{\omega_z\,L}=\frac{s\,(\dot{L},0,0)-\dot{L}\,(s,0,0)}{\omega_z\,L}=0"])
    T.par(rf"So {p1} rests at $x=-{mu}$ and {p2} at $x=1-{mu}$, as in the circular problem, although their distance changes. That is what the changing unit of length is for.")


def date_html(c, date, theme, clock="00:00"):
    """The derivation for a synodic.Conversion c."""
    T = Text(theme)
    two = c.old.synodic and c.new.synodic
    ta, tb = (c.old.key.replace("*", ""), c.new.key.replace("*", "")) if two else ("", "")
    if two and ta == tb:
        ta, tb = "1", "2"
    T.title(f"{c.old.name} → {c.new.name}")
    T.par(f"The state of a spacecraft on {date}, {clock} UTC, with the real places and speeds of the bodies.")
    unit = lambda f: (r"\mathrm{LU,\ LU/TU}" if f.synodic else r"\mathrm{km,\ km/s}")  # noqa: E731
    d = lambda f: (9, 9) if f.synodic else (3, 9)  # noqa: E731
    T.eq(rf"{numbers_state(c.state, *d(c.old))}\ {unit(c.old)}\quad\rightarrow\quad{numbers_state(c.result, *d(c.new))}\ {unit(c.new)}")
    if c.old.key == c.new.key:
        T.par("Both frames are the same, so nothing changes. Choose another one under To.")
        return T.html()
    T.head("The way", False)
    middle = f"{c.axes} axes with {BODY[c.centre]} at the origin"
    if two:
        T.par(f"Both frames turn, and their units of length change, each in its own way. The way from one to the other leads through axes that do not turn: out of the frame {c.old.name}, "
              f"to {middle}, and into the frame {c.new.name}.")
        T.par(r"The letters $\mathbf{R}$, $L$, $C$, $\omega$ and $\mu$ belong to the first frame until the spacecraft is in inertial axes, and to the second frame after that.")
    elif c.new.synodic:
        T.par("Four things change: the origin moves to the barycentre, the axes turn, the turning adds a velocity, and the units become those of the three-body problem.")
    elif c.old.synodic:
        T.par("Four things change: the units become kilometres and seconds, the turning of the axes adds a velocity, the axes turn back, and the origin moves away from the barycentre.")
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
    T.par(r"$\xi$ is the synodic state, $C$ has the synodic axes as its rows, $\mathbf{b}$ is the barycentre, $L$ the distance of the two bodies and $\omega$ the rate at which the axes turn. "
          "The sections below derive each of these and put in the numbers.")
    if c.old.synodic:
        _axes(T, c.old, c.a, c.axes, "", False)
        _out_of(T, c, "")
    if c.new.synodic:
        _axes(T, c.new, c.b, c.axes, "", c.old.synodic)
        _into(T, c, "")
    if two:
        T.head("Both turns as one matrix")
        A, B = _sub("C", ta), _sub("C", tb)
        T.par(rf"Now an index tells the two frames apart. From the axes of the first to those of the second: back with ${A}^T$, then on with ${B}$. Each element is the dot product of an axis of the second frame with one of the first:")
        T.eq(rf"C={B}\,{A}^T={numbers(c.C, 9)}")
        _angles_of(T, c.C, "The picture makes these three turns.")
        T.par("With it the position takes one line. The last term is the vector from the second barycentre to the first, along the new axes and in the new unit of length:")
        T.eq(rf"\xi_{{\mathrm{{{tb}}}}}=\frac{{1}}{{{_sub('L', tb)}}}\left[{_sub('L', ta)}\,C\,\xi_{{\mathrm{{{ta}}}}}+{B}\left({_sub(chr(92) + 'mathbf{b}', ta)}-{_sub(chr(92) + 'mathbf{b}', tb)}\right)\right]")
    else:
        T.head("The turn in the picture")
        T.par(r"Any matrix of this kind is a product of three turns, $C=R_3(u)\,R_1(i)\,R_3(\Omega)$, here from the " + ("inertial to the synodic axes." if c.new.synodic else "synodic to the inertial axes.")
              + " Three elements are enough to find the angles:")
        _angles_of(T, c.C, "")
    f = c.new if c.new.synodic else c.old
    _standing(T, f, "")
    T.head("Going back")
    T.par("The same steps in the reverse order lead back. In short:")
    if c.new.synodic:
        T.lines([r"\mathbf{q}&=L\,\xi\,,\qquad\dot{\mathbf{q}}=\omega_z\,L\,\xi'+\dot{L}\,\xi", r"\mathbf{r}&=C^T\mathbf{q}+\mathbf{b}\,,\qquad\dot{\mathbf{r}}=C^T(\dot{\mathbf{q}}+\omega\times\mathbf{q})+\dot{\mathbf{b}}"])
    else:
        T.lines([r"\mathbf{q}&=C\,(\mathbf{r}-\mathbf{b})\,,\qquad\dot{\mathbf{q}}=C\,(\dot{\mathbf{r}}-\dot{\mathbf{b}})-\omega\times\mathbf{q}", r"\xi&=\frac{\mathbf{q}}{L}\,,\qquad\xi'=\frac{\dot{\mathbf{q}}-\dot{L}\,\xi}{\omega_z\,L}"])
    T.head("Remarks")
    T.par(r"A state of the circular problem, put into these formulas on a date, is a first guess for the ephemeris: near the orbit, but not on it. "
          r"Some authors keep the mean motion as the unit of time instead of $\omega_z$; then $\xi'$ differs by the factor $\omega_z/\bar{n}$.")
    if "SE" in (c.old.key, c.new.key):
        T.par("The second body of the frame Sun–Earth synodic is the barycentre of the Earth and the Moon, as in the circular problem of this app. In the frame Sun–Earth alone it is the Earth itself, which is 4300 to "
              "4950 km away from that point and moves around it once a month.")
    T.head("Sources")
    T.par(DATE_SOURCES["two" if two else "one"])
    return T.html()


def numbers_state(s, dr, dv):
    return R.matrix_tex([[number(q, dr if j < 3 else dv)] for j, q in enumerate(s)])


def _inertial(T, c):
    r, v = c.rb
    turn = c.old.axes != c.new.axes
    move = c.old.centre != c.new.centre
    T.par("Both frames keep their directions, so there is no term from a rotation. " +
          ("The origin moves" if move else "The origin stays") + (" and the axes turn once, by the angle between the equator and the ecliptic." if turn else " and the axes are the same."))
    if move:
        T.head(f"The origin: from {BODY[c.old.centre]} to {BODY[c.new.centre]}")
        T.par(rf"$\mathbf{{s}}$ is the place of {BODY[c.new.centre]} seen from {BODY[c.old.centre]}, from the ephemeris (JPL DE440). Subtract it, component by component:")
        T.lines([r"\rho&=\mathbf{r}-\mathbf{s}"] + [rf"\rho\,[{q}]&={add(c.x[j], -c.first_b[j], digits=3)}={number(r[j], 3)}\ \mathrm{{km}}" for j, q in enumerate(XYZ)])
        T.lines([r"\dot{\rho}&=\dot{\mathbf{r}}-\dot{\mathbf{s}}"] + [rf"\dot{{\rho}}\,[{q}]&={add(c.x[3 + j], -c.first_b[3 + j], digits=9)}={number(v[j], 9)}\ \mathrm{{km/s}}" for j, q in enumerate(XYZ)])
    if turn:
        s = 1 if c.new.axes == "ECLIPJ2000" else -1
        turn_ = R.Turn(1, "ε", what="about x, the direction of the vernal equinox, which lies in both planes", sign=s)
        T.head(f"The turn ${turn_.tex()}$")
        q = _turn(T, 0, turn_, R.OBLIQUITY, r, {})
        T.par(r"$\varepsilon=84381.448''=23.4393^\circ$ is the obliquity of the ecliptic at J2000 that SPICE uses. The matrix is constant, $\dot{C}=0$, so the velocity takes the same matrix:")
        T.eq(rf"\dot{{\mathbf{{r}}}}_1=C\,\dot{{\mathbf{{r}}}}_0={numbers(c.C, 6)}{numbers(v, 9)}={numbers(c.result[3:], 9)}\ \mathrm{{km/s}}")
        assert np.allclose(q, c.result[:3], rtol=0, atol=1e-6 * (1 + np.linalg.norm(q)))


DATE_SOURCES = {
    "one": "Dei Tos and Topputo, Adv. Space Res. 59 (2017) 2117: the transformation is eq. (1), barycentre and distance are eq. (2), the axes eq. (3), and eq. (4) has the mean motion as the unit of time. Pavlak, PhD thesis, Purdue "
           "University (2013): eqs. (2.53)–(2.62), which leave out $\\omega_x$. The axes and the velocity are tested against the frames of SPICE that are defined by two vectors.",
    "two": "Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design: from one rotating frame to another through inertial axes, eqs. (5.3.15)–(5.3.21), for circular "
           "orbits. Dei Tos and Topputo, Adv. Space Res. 59 (2017) 2117: distance and axes from the ephemeris, eqs. (2) and (3). The axes and the velocity are tested against the frames of SPICE that are "
           "defined by two vectors.",
    "inertial": "NAIF, SPICE Frames Required Reading: J2000 and ECLIPJ2000. Tested against SPICE.",
}
BOOK = "Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014)"
KOON = "Koon, Lo, Marsden and Ross, Dynamical Systems, the Three-Body Problem and Space Mission Design"
WHERE = {
    "perifocal": "the product is eq. (4.47) and its elements eq. (4.48); eq. (4.49) is the transpose",
    "rsw": r"the same matrix as eqs. (4.47) and (4.48), with $u=\omega+\nu$ in place of $\omega$",
    "enu": "the matrix is eq. (5.62a)",
    "earthfixed": "velocity in a moving frame: eq. (1.66)",
    "rotating": f"velocity in a moving frame: eq. (1.66). {KOON}: position and velocity in the rotating frame are eqs. (2.3.1)–(2.3.3), written there from the rotating to the inertial frame",
    "em_se": f"velocity in a moving frame: eq. (1.66). {KOON}: from one rotating frame to another, eqs. (5.3.15)–(5.3.21). Boudad, PhD thesis, Purdue University (2022): Earth–Moon to Sun–Earth, "
             "eqs. (2.13)–(2.15); the angle of the Moon there, $\\pi$ minus the angle of the Sun by eq. (2.12), is the $\\theta$ used here",
    "euler": "3-1-3 is the classical Euler sequence, eq. (4.37); 3-2-1 is yaw, pitch and roll, eq. (4.40)",
}


def sources(key):
    return (f"{BOOK}: $R_1$, $R_2$ and $R_3$ are eqs. (4.32) to (4.34)" + (f"; {WHERE[key]}" if key in WHERE else "") + ". The twelve sequences, the "
            "axis and angle, the quaternion and the $6\\times6$ matrix are tested against SPICE.")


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
        T.par(r"One element holds a single angle, $C_{33}=\cos\beta$. The angle $\beta$ is between $0$ and $180^\circ$, so its cosine is enough:")
        T.eq(rf"\cos\beta=C_{{33}}={n(3, 3)}\quad\Rightarrow\quad\beta={deg(b)}")
        if lock:
            T.par(rf"Here $\sin\beta=0$ and the rest of the third row and column is zero. Only the sum or the difference of the other two angles is defined. With $\gamma=0$, $\alpha={deg(a)}$.")
            return
        T.par(r"In the third row, dividing one element by the other removes $\sin\beta$, which is positive. In the third column the same gives $\gamma$:")
        T.lines([rf"\frac{{C_{{31}}}}{{-C_{{32}}}}&=\frac{{\sin\alpha\,\sin\beta}}{{\cos\alpha\,\sin\beta}}=\tan\alpha\,,\quad\alpha=\mathrm{{atan2}}(C_{{31}},\,-C_{{32}})=\mathrm{{atan2}}({n(3, 1)},\ {number(-C[2, 1])})={deg(a)}",
                 rf"\frac{{C_{{13}}}}{{C_{{23}}}}&=\frac{{\sin\gamma\,\sin\beta}}{{\cos\gamma\,\sin\beta}}=\tan\gamma\,,\quad\gamma=\mathrm{{atan2}}(C_{{13}},\,C_{{23}})=\mathrm{{atan2}}({n(1, 3)},\ {n(2, 3)})={deg(c)}"])
    else:
        T.par(r"One element holds a single angle, $C_{13}=-\sin\beta$. The angle $\beta$ is between $-90^\circ$ and $90^\circ$, so its sine is enough:")
        T.eq(rf"\sin\beta=-C_{{13}}={number(-C[0, 2])}\quad\Rightarrow\quad\beta={deg(b)}")
        if lock:
            T.par(rf"Here $\cos\beta=0$ and the rest of the first row and the third column is zero. Only the sum or the difference of the other two angles is defined. With $\gamma=0$, $\alpha={deg(a)}$.")
            return
        T.par(r"In the first row, dividing one element by the other removes $\cos\beta$, which is positive. In the third column the same gives $\gamma$:")
        T.lines([rf"\frac{{C_{{12}}}}{{C_{{11}}}}&=\frac{{\cos\beta\,\sin\alpha}}{{\cos\beta\,\cos\alpha}}=\tan\alpha\,,\quad\alpha=\mathrm{{atan2}}(C_{{12}},\,C_{{11}})=\mathrm{{atan2}}({n(1, 2)},\ {n(1, 1)})={deg(a)}",
                 rf"\frac{{C_{{23}}}}{{C_{{33}}}}&=\frac{{\sin\gamma\,\cos\beta}}{{\cos\gamma\,\cos\beta}}=\tan\gamma\,,\quad\gamma=\mathrm{{atan2}}(C_{{23}},\,C_{{33}})=\mathrm{{atan2}}({n(2, 3)},\ {n(3, 3)})={deg(c)}"])


def inverse_html(C, theme):
    T = Text(theme)
    err, det = float(np.linalg.norm(C @ C.T - np.eye(3))), float(np.linalg.det(C))
    T.eq(f"C={numbers(C)}")
    T.head("Is it a rotation?", False)
    T.par(r"The rows must be perpendicular unit vectors, so $C\,C^T$ must be the identity. A determinant of $+1$ means right-handed axes.")
    T.eq(rf"C\,C^T={numbers(C @ C.T)}\,,\qquad\det C={det:.9f}")
    if err > 1e-2 or det < 0:
        T.par("<b>No.</b> " + ("It is a reflection: one axis has the wrong sign." if err <= 1e-2 else "Its rows are not perpendicular unit vectors."))
        return T.html()
    if err > 1e-9:
        U, _s, Vt = np.linalg.svd(C)
        C = U @ Vt
        T.par(r"Nearly: it was rounded. The angles below belong to the closest rotation matrix, $U\,V^T$ from the singular value decomposition $C=U\,\Sigma\,V^T$.")
    else:
        T.par("Yes.")
    T.head("Three angles in the order 3-1-3", False)
    T.par(r"This is the order of the orbital elements: for a matrix from inertial to perifocal axes, $\alpha=\Omega$, $\beta=i$ and $\gamma=\omega$. Multiplied out, as in the first tab:")
    _worked(T, C, "313")
    T.par("The function atan2 takes the sine part and the cosine part separately. Their signs decide the quadrant, which their quotient alone cannot.")
    T.head("Three angles in the order 3-2-1", False)
    T.par(r"Yaw $\alpha$, pitch $\beta$ and roll $\gamma$ of a spacecraft or an aircraft:")
    _worked(T, C, "321")
    _one_rotation(T, C)
    T.head("All twelve orders", False)
    T.par("The other orders work in the same way: one element holds the second angle alone, and two quotients give the others.")
    T.out.append("<table cellspacing='0' cellpadding='4'><tr><td><b>Order</b></td><td><b>Product</b></td>"
                 + "".join(rf"<td align='right'>$\{q}$</td>" for q in ("alpha", "beta", "gamma")) + "<td></td></tr>")
    for axes in R.EULER_SEQUENCES:
        a, b, c, lock = R.euler_angles(C, axes)
        cells = "".join(rf"<td align='right'>${number(np.degrees(q), 6)}^\circ$</td>" for q in (a, b, c))
        T.out.append(f"<tr><td>{'-'.join(axes)}</td><td>${R.Sequence.of(axes, 'αβγ').product_tex()}$</td>{cells}"
                     f"<td>{'gimbal lock: the third angle is set to 0' if lock else ''}</td></tr>")
    T.out.append("</table>")
    return T.html()
