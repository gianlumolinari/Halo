"""The diagrams of the Theory panel, drawn with the colours of the theme: <diagram>NAME</diagram> in the text.

Each one is a function that draws on a sheet of WIDTH x HEIGHT; coordinates start at the lower left corner. The curves are
computed from their equations where there is one (ellipse, hyperbola, zero-velocity curve), the others are sketches.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui

WIDTH, HEIGHT = 420, 200
BLUE, GOLD, RED, GREEN = "#3d8bff", "#e0a526", "#ef6a5f", "#2fb574"


class Sheet:
    def __init__(self, painter, theme):
        self.q, self.t = painter, theme

    def _p(self, p):
        return QtCore.QPointF(float(p[0]), HEIGHT - float(p[1]))

    def color(self, c):
        return QtGui.QColor({None: self.t["text"], "dim": self.t["text_muted"]}.get(c, c))

    def pen(self, c, w=1.6, dash=False):
        p = QtGui.QPen(self.color(c), w)
        p.setCapStyle(QtCore.Qt.RoundCap)
        p.setJoinStyle(QtCore.Qt.RoundJoin)
        if dash:
            p.setDashPattern([3.0, 3.0])
        self.q.setPen(p)
        self.q.setBrush(QtCore.Qt.NoBrush)

    def curve(self, x, y, c=None, w=1.6, dash=False):
        self.pen(c, w, dash)
        self.q.drawPolyline(QtGui.QPolygonF([self._p(p) for p in zip(x, y)]))

    def line(self, a, b, c="dim", w=1.2, dash=False):
        self.curve((a[0], b[0]), (a[1], b[1]), c, w, dash)

    def arrow(self, a, b, c=None, w=1.8):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        self.line(a, b - 6 * d, c, w)
        self.q.setPen(QtCore.Qt.NoPen)
        self.q.setBrush(self.color(c))
        self.q.drawPolygon(QtGui.QPolygonF([self._p(p) for p in (b, b - 9 * d + 3.6 * n, b - 9 * d - 3.6 * n)]))

    def disc(self, p, r, c=None):
        self.q.setPen(QtCore.Qt.NoPen)
        self.q.setBrush(self.color(c))
        self.q.drawEllipse(self._p(p), r, r)

    def circle(self, p, r, c="dim", w=1.2, dash=False, start=0.0, stop=360.0):
        a = np.radians(np.linspace(start, stop, 90))
        self.curve(p[0] + r * np.cos(a), p[1] + r * np.sin(a), c, w, dash)

    def ellipse(self, p, a, b, turn=0.0, c="dim", w=1.4, dash=False):
        s, k = np.linspace(0, 2 * np.pi, 160), np.radians(turn)
        x, y = a * np.cos(s), b * np.sin(s)
        self.curve(p[0] + x * np.cos(k) - y * np.sin(k), p[1] + x * np.sin(k) + y * np.cos(k), c, w, dash)

    def math(self, p, tex, c=None, size=13.5, at="c"):
        """A formula centred on the point, or beginning (l) or ending (r) there."""
        from .tex import layout
        b = layout(tex, size)
        x = p[0] - {"l": 0.0, "c": 0.5, "r": 1.0}[at] * b.width
        self.q.setPen(QtGui.QPen(self.color(c), 0.2))
        self.q.setBrush(self.color(c))
        self.q.drawPath(b.path.translated(x, HEIGHT - p[1] + 0.5 * (b.up - b.down)))

    def text(self, p, words, c="dim", at="c", size=11):
        f = QtGui.QFont(QtGui.QGuiApplication.font())
        f.setPixelSize(size)
        self.q.setFont(f)
        self.q.setPen(self.color(c))
        w = QtGui.QFontMetricsF(f).horizontalAdvance(words)
        self.q.drawText(QtCore.QPointF(p[0] - {"l": 0.0, "c": 0.5, "r": 1.0}[at] * w, HEIGHT - p[1] + 0.36 * size), words)


# ------------------------------------------------------------------ the diagrams
def orbit(s):
    a, e = 96.0, 0.55
    c, f = np.array([212.0, 92.0]), np.array([212.0 + a * e, 92.0])
    s.ellipse(c, a, a * np.sqrt(1 - e**2), c=BLUE, w=2.2)
    s.line(c - [a, 0], c + [a, 0], dash=True)
    s.disc(f, 11, GOLD)
    nu = np.radians(112)
    r = a * (1 - e**2) / (1 + e * np.cos(nu))
    p = f + r * np.array([np.cos(nu), np.sin(nu)])
    v = np.array([-np.sin(nu), e + np.cos(nu)])
    s.arrow(f, p)
    s.arrow(p, p + 46 * v / np.linalg.norm(v), RED)
    s.disc(p, 4.5)
    s.circle(f, 27, None, 1.1, start=0, stop=112)
    s.math(f + [31, 27], r"\nu")
    s.math(0.5 * (f + p) + [-13, -5], "r")
    s.math(p + [-52, 10], r"\mathbf{v}", RED)
    s.math((c[0] + a + 8, 102), r"r_p=a(1-e)", at="l", size=12)
    s.math((c[0] - a - 8, 102), r"r_a=a(1+e)", at="r", size=12)
    s.text((c[0] + a + 8, 84), "periapsis", at="l")
    s.text((c[0] - a - 8, 84), "apoapsis", at="r")


def flyby(s):
    """A hyperbola with its two asymptotes and the turn."""
    e, a = 1.75, 34.0
    f, axis = np.array([176.0, 78.0]), np.radians(68)
    lim = np.arccos(-1 / e)
    nu = np.linspace(-lim + 0.13, lim - 0.13, 200)
    r = a * (e**2 - 1) / (1 + e * np.cos(nu))
    s.curve(f[0] + r * np.cos(nu + axis), f[1] + r * np.sin(nu + axis), BLUE, 2.2)
    centre = f + a * e * np.array([np.cos(axis), np.sin(axis)])
    for k in (-1, 1):                                        # the asymptotes, seen from their crossing
        d = np.array([np.cos(axis + k * lim), np.sin(axis + k * lim)])
        s.line(centre, centre + 150 * d, dash=True)
    i, o = (np.array([np.cos(axis + k * lim), np.sin(axis + k * lim)]) for k in (1, -1))
    i = -i                                                   # direction of arrival on one side, of departure on the other
    s.line(centre, centre + 84 * i, dash=True)
    t0, t1 = np.degrees(np.arctan2(i[1], i[0])), np.degrees(np.arctan2(o[1], o[0]))
    s.circle(centre, 40, GOLD, 1.5, start=min(t0, t1), stop=max(t0, t1))
    m = np.radians(0.5 * (t0 + t1))
    s.math(centre + 53 * np.array([np.cos(m), np.sin(m)]), r"\delta", GOLD)
    p = f + a * (e - 1) * np.array([np.cos(axis), np.sin(axis)])
    s.disc(f, 14, "dim")
    s.arrow(f, p)
    s.math(f + [18, -1], "r_p", at="l")
    A = centre - 158 * i
    s.arrow(A - 2 * i, A + 44 * i, RED)
    B = centre + 104 * o
    s.arrow(B, B + 46 * o, RED)
    s.math(A + [26, 19], r"\mathbf{v}_\infty^-", RED)
    s.math(B + [38, 14], r"\mathbf{v}_\infty^+", RED)
    s.text((412, 184), "equal excess speeds,", at="r")
    s.text((412, 169), "different directions", at="r")


def lambert(s):
    f = np.array([200.0, 78.0])
    r1, r2 = f + [118.0, 8.0], f + [-86.0, 74.0]
    s.disc(f, 11, GOLD)
    # the conic through both points about the focus: r = p / (1 + e cos(θ - w)), fitted for e = 0.42
    d1, d2 = np.linalg.norm(r1 - f), np.linalg.norm(r2 - f)
    t1, t2 = np.arctan2(*(r1 - f)[::-1]), np.arctan2(*(r2 - f)[::-1])
    w = np.linspace(-np.pi, np.pi, 20001)
    e = 0.30
    w = w[np.argmin(np.abs(d1 * (1 + e * np.cos(t1 - w)) - d2 * (1 + e * np.cos(t2 - w))))]
    p = d1 * (1 + e * np.cos(t1 - w))
    th = np.linspace(t1, t2, 100)
    r = p / (1 + e * np.cos(th - w))
    s.curve(f[0] + r * np.cos(th), f[1] + r * np.sin(th), BLUE, 2.4)
    th = np.linspace(t2, t1 + 2 * np.pi, 160)
    r = p / (1 + e * np.cos(th - w))
    s.curve(f[0] + r * np.cos(th), f[1] + r * np.sin(th), "dim", 1.0, True)
    s.arrow(f, r1)
    s.arrow(f, r2)
    s.line(r1, r2, dash=True)
    for t, n, q in ((t1, "1", r1), (t2, "2", r2)):
        v = np.array([-np.sin(t), np.cos(t)]) + e * np.array([-np.sin(w), np.cos(w)])
        s.arrow(q, q + 38 * v / np.linalg.norm(v), RED)
        s.disc(q, 4.5)
        s.math(q + 50 * v / np.linalg.norm(v), rf"\mathbf{{v}}_{n}", RED)
    s.math(0.55 * r1 + 0.45 * f + [4, -13], r"\mathbf{r}_1")
    s.math(0.5 * (r2 + f) + [-13, -9], r"\mathbf{r}_2")
    s.math(0.6 * r1 + 0.4 * r2 + [2, -10], "c", "dim")
    s.math((330, 160), r"\Delta t", BLUE, at="l")
    s.text((354, 160), "given", at="l")


def pump(s):
    """The velocity triangle of a flyby seen from the central body."""
    o, tip = np.array([50.0, 78.0]), np.array([300.0, 78.0])
    R = 70.0
    s.circle(tip, R, "dim", 1.2, True)
    s.arrow(o, tip)
    for a, c, n in ((118, BLUE, "-"), (62, GREEN, "+")):
        q = tip + R * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        s.arrow(tip, q, RED)
        s.arrow(o, q, c)
        s.math(q + [-16 if n == "-" else 14, 10], rf"\mathbf{{V}}^{n}", c)
    s.circle(tip, 26, GOLD, 1.5, start=62, stop=118)
    s.math(tip + [0, 38], r"\delta", GOLD)
    s.math((170, 64), r"\mathbf{V}_M")
    s.math(tip + [38, 25], r"v_\infty", RED)
    s.text((50, 184), "The flyby moves the end point along the circle", at="l")


def axes(s):
    o, a, L = np.array([120.0, 40.0]), np.radians(28), 125.0
    x, y = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    s.arrow(o, o + [150, 0], "dim")
    s.arrow(o, o + [0, 145], "dim")
    s.arrow(o, o + 150 * x, BLUE)
    s.arrow(o, o + 145 * y, BLUE)
    r = L * np.array([np.cos(np.radians(58)), np.sin(np.radians(58))])
    s.arrow(o, o + r, RED, 2.2)
    for u, c in (((1.0, 0.0), "dim"), ((0.0, 1.0), "dim"), (x, BLUE), (y, BLUE)):
        s.line(o + r, o + (r @ np.asarray(u)) * np.asarray(u), c, 1.0, True)
    s.circle(o, 42, GOLD, 1.5, start=0, stop=28)
    s.math(o + [51, 12], r"\theta", GOLD)
    s.math(o + [158, 0], "x", "dim")
    s.math(o + [0, 153], "y", "dim")
    s.math(o + 158 * x, "x'", BLUE)
    s.math(o + 153 * y, "y'", BLUE)
    s.math(o + r + [9, 7], r"\mathbf{r}", RED)
    s.math((292, 152), r"x'=x\,\cos\theta+y\,\sin\theta", at="l", size=11.5)
    s.math((292, 130), r"y'=y\,\cos\theta-x\,\sin\theta", at="l", size=11.5)
    s.text((292, 104), "one vector,", at="l")
    s.text((292, 90), "two reference frames", at="l")


def cr3bp(s):
    """Primaries, L1 to L5 and the zero-velocity curve through L2; mu = 0.1 to keep the distances visible."""
    mu, k = 0.1, 62.0
    c = np.array([190.0, 100.0])
    X, Y = np.meshgrid(np.linspace(-1.75, 1.85, 361), np.linspace(-1.45, 1.45, 291))
    g = lambda x: x - (1 - mu) * (x + mu) / abs(x + mu)**3 - mu * (x - 1 + mu) / abs(x - 1 + mu)**3  # noqa: E731
    L = []
    for lo, hi in ((0.3, 0.85), (0.95, 1.6), (-1.5, -0.8)):
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
        L.append(lo)
    C = L[1]**2 + 2 * (1 - mu) / abs(L[1] + mu) + 2 * mu / abs(L[1] - 1 + mu) - 0.02      # the gap at L2 is just open
    U = X**2 + Y**2 + 2 * (1 - mu) / np.hypot(X + mu, Y) + 2 * mu / np.hypot(X - 1 + mu, Y)
    from pyqtgraph import isocurve
    s.pen("dim", 1.2)
    path = QtGui.QPainterPath()
    for l in isocurve(U.T, C, connected=True):
        q = np.asarray(l, float)
        x, y = c[0] + k * (-1.75 + 0.01 * q[:, 0]), c[1] + k * (-1.45 + 0.01 * q[:, 1])
        path.addPolygon(QtGui.QPolygonF([s._p(p) for p in zip(x, y)]))
    s.q.drawPath(path)
    at = lambda x, y: c + k * np.array([x, y])  # noqa: E731
    s.arrow(at(-1.95, 0), at(2.05, 0), "dim", 1.0)
    s.arrow(at(0, -1.45), at(0, 1.5), "dim", 1.0)
    s.math(at(2.13, 0), "x", "dim")
    s.math(at(0.1, 1.47), "y", "dim")
    p1, p2, sc = at(-mu, 0), at(1 - mu, 0), at(0.62, 0.98)
    s.arrow(p1, sc, GREEN, 1.4)
    s.arrow(p2, sc, GREEN, 1.4)
    s.disc(p1, 10, GOLD)
    s.disc(p2, 5.5, BLUE)
    s.disc(sc, 4)
    s.math(0.5 * (p1 + sc) + [-9, 8], "r_1", GREEN)
    s.math(0.5 * (p2 + sc) + [12, 4], "r_2", GREEN)
    s.math(p1 + [-3, -19], r"-\mu", size=12)
    s.math(p2 + [0, -18], r"1-\mu", size=12)
    for n, x in enumerate(L, 1):
        s.disc(at(x, 0), 2.6, RED)
        s.math(at(x, 0) + [(-9, 11, -1)[n - 1], (-11, 11, 12)[n - 1]], f"L_{n}", RED, 11.5)
    for n, y in ((4, 1), (5, -1)):
        q = at(0.5 - mu, y * np.sqrt(3) / 2)
        s.disc(q, 2.6, RED)
        s.math(q + [-12, 5 * y], f"L_{n}", RED, 11.5)
    s.text((412, 184), "rotating frame", at="r")
    s.text((412, 170), "of the primaries", at="r")
    s.text((12, 184), "zero-velocity curve", at="l")


def shooting(s):
    s.line((50, 60), (380, 60), "dim", 1.2)
    s.math((390, 60), "xz", "dim", 12, "l")
    a = np.linspace(0, np.pi, 120)
    x = lambda q: 215 - 115 * np.cos(q)  # noqa: E731
    s.curve(x(a), 60 + 92 * np.sin(a), GREEN, 2.4)
    s.curve(x(a), 60 - 53 * np.sin(a), "dim", 1.0, True)
    b = np.linspace(0, 1, 120)
    y = 60 + 112 * np.sin(np.pi * b) * (1 - 0.12 * b) + 0.0 * b
    s.curve(100 + 262 * b**1.25 + 0 * b, y, RED, 1.8, True)
    s.disc((100, 60), 4.5)
    s.disc((330, 60), 4.5, GREEN)
    s.disc((362, 60), 4.5, RED)
    s.arrow((100, 60), (100, 104))
    s.math((91, 88), r"\dot{y}_0", at="r")
    s.math((92, 46), r"(x_0,\,z_0)", at="r", size=12)
    s.arrow((362, 60), (380, 24), RED)
    s.math((372, 88), r"\dot{x}\neq0", RED, 12, "l")
    s.arrow((330, 60), (330, 18), GREEN)
    s.math((325, 26), r"\dot{x}=0", GREEN, 12, "r")
    s.text((262, 178), "initial guess", RED, "l")
    s.text((200, 137), "corrected", GREEN)
    s.text((205, 32), "second half by")
    s.text((205, 19), "symmetry")


def manifold(s):
    c = np.array([210.0, 100.0])
    f = lambda q: 200 / (1 + np.exp(-q))  # noqa: E731
    t = np.linspace(-1, 1, 60)
    for k in (-1, 1):                                        # unstable along one diagonal, stable along the other
        s.curve(c[0] + k * 170 * np.abs(t[30:]), c[1] + k * (62 * t[30:] + 16 * t[30:]**2), RED, 2.2)
        s.curve(c[0] + k * 170 * np.abs(t[30:]), c[1] - k * (62 * t[30:] + 16 * t[30:]**2), GREEN, 2.2)
        m = np.array([k * 98.0, k * 41.0])
        d = np.array([k * 170.0, k * 80.0]) / np.hypot(170, 80)
        s.arrow(c + m, c + m + 14 * d, RED)
        m, d = np.array([k * 98.0, -k * 41.0]), np.array([-k * 170.0, k * 80.0]) / np.hypot(170, 80)
        s.arrow(c + m, c + m + 14 * d, GREEN)
    for k in (-1, 1):                                        # neighbours: come in, turn, leave
        h = np.linspace(-1.5, 1.5, 90)
        s.curve(c[0] + 62 * np.sinh(h), c[1] + k * 24 * np.cosh(h), "dim", 1.0, True)
        s.curve(c[0] + k * 58 * np.cosh(h), c[1] + 24 * np.sinh(h), "dim", 1.0, True)
    s.disc(c, 5.5, GOLD)
    s.text(c + [0, -19], "periodic orbit", GOLD)
    s.math((356, 182), r"\mathbf{v}_u,\ \lambda_u>1", RED, 12, "r")
    s.math((356, 18), r"\mathbf{v}_s,\ \lambda_s<1", GREEN, 12, "r")
    s.text((64, 182), "stable", GREEN, "l")
    s.text((64, 18), "unstable", RED, "l")


def transfer(s):
    e, m = np.array([70.0, 92.0]), np.array([316.0, 92.0])
    s.circle(e, 26, "dim", 1.4)
    s.disc(e, 14, BLUE)
    s.disc(m, 8, "dim")
    o = np.array([368.0, 100.0])
    s.ellipse(o, 15, 46, c=GOLD, w=2.4)
    t = np.linspace(0, 1, 90)
    P = lambda a, b, c, d: (1 - t)[:, None]**3 * a + 3 * (1 - t)[:, None]**2 * t[:, None] * b + 3 * (1 - t)[:, None] * t[:, None]**2 * c + t[:, None]**3 * d  # noqa: E731
    start, join, end = e + [0, 26], np.array([258.0, 150.0]), o + [0, 46]
    s.curve(*P(start, start + [40, 40.0], join - [80, 4.0], join).T, None, 2.0)
    s.curve(*P(join, join + [36, 2.0], end + [-40, 14.0], end).T, GREEN, 2.2)
    s.disc(start, 4, RED)
    s.disc(join, 4, RED)
    s.math(start + [-6, 14], r"\Delta\mathbf{v}_1", RED, at="r")
    s.math(join + [0, 17], r"\Delta\mathbf{v}_2", RED)
    s.text((166, 124), "transfer", None, "l")
    s.text((318, 176), "stable manifold", GREEN)
    s.text(e + [0, -40], "parking orbit")
    s.text(o + [0, -62], "target orbit", GOLD)


def leapfrog(s):
    a = np.radians(np.linspace(150, 20, 90))
    c, R = np.array([210.0, -40.0]), 205.0
    s.curve(c[0] + R * np.cos(a), c[1] + R * 0.95 * np.sin(a), "dim", 1.2, True)
    p = [np.array([52.0, 62.0]), np.array([112.0, 126.0]), np.array([196.0, 151.0]), np.array([280.0, 146.0]), np.array([352.0, 104.0])]
    for i, (q, w) in enumerate(zip(p, p[1:])):
        s.line(q, w, BLUE, 2.2)
    for i in (1, 3):
        d = c + [0, 20] - p[i]
        s.arrow(p[i], p[i] + 44 * d / np.linalg.norm(d), RED)
    for i, q in enumerate(p):
        s.disc(q, 4.5 if i % 2 == 0 else 3.2, None if i % 2 == 0 else RED)
    s.math(p[0] + [10, -8], r"\mathbf{q}_0", at="l")
    s.math(p[2] + [0, 14], r"\mathbf{q}_1")
    s.math(p[4] + [10, 6], r"\mathbf{q}_2", at="l")
    s.text((70, 108), "drift, h/2", BLUE, "r")
    s.text((146, 86), "kick, h", RED, "l")
    s.text((160, 152), "drift, h/2", BLUE, "r")
    s.text((210, 40), "kick: change of velocity; drift: change of position")


def intervals(s):
    """States of a file, each flown to the next; the step of the velocity at a burn."""
    x = np.linspace(40, 380, 6)
    y = lambda q: 50 + 95 * np.sin((q - 40) / 340 * np.pi * 0.62)  # noqa: E731
    Y = y(x) + np.array([0, 0, 0, 16, 34, 50])
    for i in range(5):
        t = np.linspace(0, 1, 40)
        end = Y[i + 1] - (14 if i == 2 else 0)
        s.curve(x[i] + (x[i + 1] - x[i]) * t, Y[i] + (end - Y[i]) * t + 9 * t * (1 - t), RED if i == 2 else BLUE, 2.0)
    s.line((x[3], Y[3] - 14), (x[3], Y[3]), RED, 2.4)
    for q in zip(x, Y):
        s.disc(q, 4)
    s.math((x[3] + 8, Y[3] - 10), r"\delta\mathbf{r},\ \delta\mathbf{v}", RED, at="l")
    s.text((x[0], Y[0] - 16), "states of the file", None, "l")
    s.text((x[1] + 8, Y[1] - 6), "propagated in the model", BLUE, "l")
    s.text((x[3] + 8, Y[3] - 28), "manoeuvre", RED, "l")


def islands(s):
    """Closed curves around a stable point, the crossing curves of an unstable one between them."""
    x = np.linspace(40, 380, 300)
    k = 2 * np.pi / 170
    for level in (0.25, 0.55, 0.8):
        for c0 in (125, 295):
            u = np.linspace(-1, 1, 200) * np.arccos(1 - 2 * level**2)
            h = 52 * np.sqrt(np.maximum(level**2 - np.sin(u / 2) ** 2, 0))
            s.curve(np.r_[c0 + u / k, (c0 + u / k)[::-1]], np.r_[104 + h, (104 - h)[::-1]], BLUE, 1.6)
    h = 52 * np.abs(np.cos((x - 40) * k / 2 - np.pi / 2))
    s.curve(x, 104 + h, RED, 2.0)
    s.curve(x, 104 - h, GREEN, 2.0)
    for d in (68, 78):
        s.curve(x, 104 + d + 4 * np.cos((x - 125) * k), "dim", 1.2)
        s.curve(x, 104 - d - 4 * np.cos((x - 125) * k), "dim", 1.2)
    for c0 in (125, 295):
        s.disc((c0, 104), 5, GOLD)
    for c0 in (40, 210, 380):
        s.disc((c0, 104), 4)
    s.text((125, 88), "stable", GOLD)
    s.text((210, 66), "unstable", None)
    s.text((210, 12), "each closed curve: one quasi-periodic trajectory")


def valleys(s):
    """A cost function with two minima, and the iterates of a search that converges to the nearer, higher one."""
    s.arrow((40, 24), (392, 24), "dim", 1.2)
    s.arrow((40, 24), (40, 190), "dim", 1.2)
    J = lambda q: 108 + 46 * np.cos((q - 40) / 340 * 4 * np.pi) - 16 * np.sin((q - 40) / 340 * 2 * np.pi - 1.2)  # noqa: E731
    x = np.linspace(48, 374, 300)
    s.curve(x, J(x), BLUE, 2.2)
    q = np.array([231.0, 254.0, 275.0, 290.0, 296.0])
    for a, b in zip(q, q[1:]):
        s.line((a, J(a)), (b, J(b)), GOLD, 1.8)
    for a in q:
        s.disc((a, J(a)), 4, GOLD)
    s.text((q[0] + 8, J(q[0]) + 8), "initial guess", GOLD, "l")
    s.text((296, J(296.0) - 18), "local minimum", None)
    s.text((126, J(126.0) - 18), "global minimum", GREEN)
    s.math((384, 38), r"\tau", "dim")
    s.math((58, 186), r"\Delta v", "dim")


def section(s):
    """Two tubes cut by a plane."""
    s.arrow((60, 26), (380, 26), "dim", 1.2)
    s.arrow((60, 26), (60, 190), "dim", 1.2)
    s.math((388, 26), "y", "dim")
    s.math((49, 186), r"\dot{y}", "dim")
    s.ellipse((178, 104), 88, 50, 18, RED, 2.2)
    s.ellipse((258, 104), 84, 50, -24, GREEN, 2.2)
    t = np.linspace(0, 2 * np.pi, 4000)
    pts = lambda c, a, b, k: np.c_[c[0] + a * np.cos(t) * np.cos(k) - b * np.sin(t) * np.sin(k), c[1] + a * np.cos(t) * np.sin(k) + b * np.sin(t) * np.cos(k)]  # noqa: E731
    A = pts((178, 104), 88, 50, np.radians(18))
    k = np.radians(-24)
    q = (A - [258, 104]) @ np.array([[np.cos(k), -np.sin(k)], [np.sin(k), np.cos(k)]])
    g = (q[:, 0] / 84)**2 + (q[:, 1] / 50)**2 - 1
    for i in np.nonzero(np.sign(g[:-1]) != np.sign(g[1:]))[0]:
        s.disc(A[i], 5, GOLD)
    s.text((92, 176), "unstable manifold", RED, "l")
    s.text((372, 176), "stable manifold", GREEN, "r")
    s.text((219, 104), "transit", None)
    s.text((219, 42), "intersection: heteroclinic connection", GOLD)


def arcs(s):
    """The periodic orbit divided into arcs in the ephemeris model: with defects before the correction, continuous after it."""
    n = 6
    for c, gap, words, col in ((np.array([108.0, 92.0]), 1.0, "initial guess: defects", RED), (np.array([312.0, 92.0]), 0.0, "corrected: continuous", GREEN)):
        s.ellipse(c, 74, 48, c="dim", w=1.2, dash=True)
        s.disc(c + [-24, 0], 8, GOLD)
        shape = lambda a: 1 + 0.05 * np.cos(3 * a + 0.6) + 0.035 * np.sin(2 * a)  # noqa: E731
        for k in range(n):
            a = np.linspace(2 * np.pi * k / n + 0.35, 2 * np.pi * (k + 1) / n + 0.35, 40)
            u = np.linspace(0, 1, 40)
            r = shape(a) if not gap else 1 + 0.17 * (-1) ** k * u**2
            x, y = c[0] + 74 * r * np.cos(a), c[1] + 48 * r * np.sin(a)
            s.curve(x, y, BLUE, 2.2)
            s.disc((x[0], y[0]), 3.4)
            if gap:
                b = 2 * np.pi * (k + 1) / n + 0.35
                s.line((x[-1], y[-1]), (c[0] + 74 * np.cos(b), c[1] + 48 * np.sin(b)), RED, 2.0)
        s.text((c[0], 176), words, col)
    s.arrow((200, 92), (224, 92), None, 1.8)
    s.text((210, 12), "dashed: the periodic orbit of the CR3BP", "dim")


def stability(s):
    """A perturbation in the plane of the orbit and one out of it, and the two kinds of linear motion that follow."""
    # the orbit from above
    c = np.array([105.0, 138.0])
    s.ellipse(c, 62, 34, c=BLUE, w=2.0)
    s.disc(c + [-22, 0], 6, GOLD)
    p = c + [62 * np.cos(0.75), 34 * np.sin(0.75)]
    s.disc(p, 3.6)
    s.arrow(p, p + [21, 17], RED, 2.2)
    s.text((105, 190), "in-plane perturbation: ν in plane", None)
    # the orbit from the side
    d = np.array([315.0, 136.0])
    s.ellipse(d, 66, 12, c=BLUE, w=2.0)
    s.disc(d + [-22, 0], 6, GOLD)
    p = d + [66 * np.cos(-0.7), 12 * np.sin(-0.7)]
    s.disc(p, 3.6)
    s.arrow(p, p + [0, 34], RED, 2.2)
    s.text((315, 190), "out-of-plane perturbation: ν vertical", None)
    s.line((14, 92), (406, 92), "dim", 0.8)
    # what follows
    t = np.linspace(0, 1, 240)
    for x0, words, tex, y, col in ((24, "oscillation", r"|\nu|<1", 9 * np.cos(2 * np.pi * 3.3 * t), GREEN),
                                   (234, "growth", r"|\nu|>1", 1.4 * np.exp(3.35 * t), RED)):
        s.arrow((x0, 34), (x0 + 168, 34), "dim", 1.0)
        s.curve(x0 + 150 * t, 34 + y, col, 2.0)
        s.math((x0 + 24, 74), tex, col, 12.5)
        s.text((x0 + 56, 74), words, None, at="l")
        s.text((x0 + 84, 12), "periods", "dim")


def azimuth(s):
    c, R = np.array([190.0, 100.0]), 82.0
    s.circle(c, R, "dim", 1.4)
    s.ellipse(c, R, 20, 0, "dim", 1.0, True)
    s.line(c - [0, R + 10], c + [0, R + 10], "dim", 1.0, True)
    t = np.linspace(np.pi, 2 * np.pi, 90)                    # the half of the orbit in front
    k = np.radians(38)
    x, y = R * np.cos(t), 26 * np.sin(t)
    X, Y = x * np.cos(k) - y * np.sin(k), x * np.sin(k) + y * np.cos(k)
    s.curve(c[0] + X, c[1] + Y, BLUE, 2.2)
    i = 52
    p, d = c + [X[i], Y[i]], np.array([X[i + 1] - X[i], Y[i + 1] - Y[i]])
    d /= np.linalg.norm(d)
    s.arrow(p, p + 46 * d, RED)
    s.arrow(p, p + [0, 46])
    a = np.degrees(np.arctan2(d[1], d[0]))
    s.circle(p, 26, GOLD, 1.5, start=a, stop=90)
    s.math(p + 36 * np.array([np.cos(np.radians(0.5 * (a + 90))), np.sin(np.radians(0.5 * (a + 90)))]), r"\beta", GOLD)
    s.disc(p, 4.5)
    s.text(p + [0, 55], "north", None)
    s.text((286, 146), "launch site at", at="l")
    s.text((286, 131), "latitude", at="l")
    s.math((336, 131), r"\varphi", at="l", size=12)
    s.text((286, 108), "orbit with", BLUE, "l")
    s.text((286, 93), "inclination", BLUE, "l")
    s.math((354, 93), "i", BLUE, at="l", size=12)


DIAGRAMS = {f.__name__: f for f in (orbit, flyby, lambert, pump, axes, cr3bp, shooting, manifold, transfer, leapfrog, intervals, islands, valleys, section, arcs, stability, azimuth)}


def image(name, theme, dpr=2.0) -> QtGui.QImage:
    im = QtGui.QImage(int(WIDTH * dpr), int(HEIGHT * dpr), QtGui.QImage.Format_ARGB32_Premultiplied)
    im.fill(QtCore.Qt.transparent)
    q = QtGui.QPainter(im)
    q.setRenderHint(QtGui.QPainter.Antialiasing)
    q.setRenderHint(QtGui.QPainter.TextAntialiasing)
    q.scale(dpr, dpr)
    DIAGRAMS[name](Sheet(q, theme))
    q.end()
    im.setDevicePixelRatio(dpr)
    return im
