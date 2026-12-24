"""Solar System atlas, comet Oterma: its passages of Jupiter from the Sun and in the frame that turns with Jupiter, side by side."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import oterma as O
from .frames_text import Text, number
from .theme import current_theme
from .views import Animation, pen, plot2d, zero_velocity_lines

REAL, MODEL, JUP, SUN = (90, 180, 255), (255, 180, 80), (224, 184, 133), (255, 214, 96)
GATE, STABLE, UNSTABLE, WALL = (235, 235, 245), (95, 225, 150), (255, 110, 110), (120, 135, 165)
SOURCES = ("Koon, Lo, Marsden and Ross, Chaos 10 (2000), pages 427 to 469. Path of the comet: JPL Horizons, 39P. Planet: JPL DE440.")


class OtermaTab(QtWidgets.QWidget):
    """Two pictures on one clock: seen from the Sun, and in the frame that turns with Jupiter. The words are in the Theory panel."""

    def __init__(self, page):
        super().__init__(page)
        self.page, self._shown = page, None
        self.model = QtWidgets.QCheckBox("Three-body problem")
        self.model.setToolTip("One trajectory of the circular three-body problem of the Sun and Jupiter, fitted to the real path")
        self.model.setChecked(True)
        self.tubes = QtWidgets.QCheckBox("Tubes of L1 and L2")
        self.tubes.setToolTip("In the right picture. Green: paths that lead into a gate. Red: paths that come out of it. Only the side away from Jupiter.")
        top = QtWidgets.QHBoxLayout()
        top.setContentsMargins(6, 4, 6, 0)
        for w in (self.model, self.tubes):
            top.addWidget(w)
        top.addStretch(1)
        self.sun, self.anim = Animation(), Animation()
        self.sun.follow(self.anim)
        self.plot = plot2d("Period of the comet divided by that of Jupiter", "year", "P / P of Jupiter")
        self.now = None
        self.text = page.live_text(self, diagram="manifold")
        self.text.first = True
        self.pair = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        for name, w in (("Seen from the Sun (inertial frame)", self.sun), ("Turning with Jupiter (synodic frame)", self.anim)):
            box = QtWidgets.QWidget()
            v = QtWidgets.QVBoxLayout(box)
            v.setContentsMargins(4, 2, 4, 0)
            v.setSpacing(2)
            head = QtWidgets.QLabel(name)
            head.setObjectName("h3")
            v.addWidget(head)
            v.addWidget(w, 1)
            self.pair.addWidget(box)
        self.pair.setSizes([500, 500])
        body = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        body.addWidget(self.pair)
        body.addWidget(self.plot)
        body.setSizes([560, 190])
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(body, 1)
        self.model.toggled.connect(self.draw)
        self.tubes.toggled.connect(self.draw)

    def showEvent(self, e):
        super().showEvent(e)
        if self._shown != current_theme():
            self.compute()

    def theme_changed(self):
        self._shown = None
        if self.isVisible():
            self.compute()

    def compute(self):
        self.y = np.arange(O.SPAN[0], O.SPAN[1], 0.02)
        self.x, self.m = O.real(self.y), O.three_body(self.y)
        self.p, self.q = O.real_period_ratio(self.y), O.period_ratio(self.m)
        self.info = O.summary()
        self._shown = current_theme()
        self.draw()
        self._draw_plot()
        self.text.set_math(text_html(self.info, current_theme()))

    # ---- drawing
    def draw(self, *_):
        if self._shown is None:
            return
        at = self.anim.slider.value() if self.anim.t is not None else 0
        fitted = self.model.isChecked()
        m, y = O.model(), self.y
        for turning, view in ((False, self.sun), (True, self.anim)):              # the second one leads
            if turning:
                a, b = self.x[:, :3], self.m[:, :3]
                sun, jup = np.array([-m.mu, 0, 0]), np.array([1 - m.mu, 0, 0])
            else:
                a, b = O.about_the_sun(y, self.x), O.about_the_sun(y, self.m)
                sun, jup = np.zeros(3), O.about_the_sun(y, np.tile([1 - m.mu, 0, 0, 0, 0, 0], (len(y), 1)))
            bodies = [dict(name="Jupiter", pos=jup, color=JUP, size=12)] + ([dict(name="", pos=b, color=MODEL, size=9)] if fitted else [])
            view.load(y, a, bodies, static=lambda s, q=(turning, a, b, sun, jup, fitted): self._static(s, *q), extent=1.7, info=None if turning else self._info,
                      start=at, fmt_time=O.date_of, speeds=(("slow", 1.0), ("normal", 3.0), ("fast", 9.0)), speed_index=1, grid=False, sc_color=REAL,
                      trail_color=REAL, trail=6.0)
            view.scene.setCameraPosition(distance=4.0, elevation=89.9, azimuth=-90)

    def _static(self, s, turning, a, b, sun, jup, fitted):
        m = O.model()
        s.body("sun", sun, 0.05, SUN)
        s.line(a, REAL, 1.4, 0.55)
        legend = [(REAL, "Comet, real path (JPL)")]
        if fitted:
            s.line(b, MODEL, 1.4, 0.55)
            legend.append((MODEL, "Three-body problem"))
        if turning:
            for q in zero_velocity_lines(m.mu, O.fit()["jacobi"], (-1.7, 1.7), (-1.7, 1.7), 700):
                s.line(q, WALL, 1.6, 0.9)
            for L, d in O.gates().items():
                s.line(d["orbit"][:, :3], GATE, 2.4)
                p = np.asarray(m.lagrange_points()[L])
                s.label(p + [0, 0.11 if L == "L1" else -0.11, 0], L, (235, 235, 245), 11)
                if self.tubes.isChecked():
                    s.lines([q[:, :3] for q in d["stable"]], STABLE, 1.0, 0.35)
                    s.lines([q[:, :3] for q in d["unstable"]], UNSTABLE, 1.0, 0.35)
            legend += [(WALL, "Edge of the region it cannot enter"), (GATE, "Orbits in the gates")]
            if self.tubes.isChecked():
                legend += [(STABLE, "Tubes that lead in"), (UNSTABLE, "Tubes that lead out")]
        else:
            s.line(jup[self.y < O.SPAN[0] + 11.9], JUP, 1.2, 0.5)
            legend = []                                    # the colours are those of the other picture
        s.set_legend(legend)

    def _info(self, i):
        self._mark(i)
        au = O.model().lstar / 149597870.7
        f = lambda v: f"{v:.2f}" if v < 9.95 else "–"                              # noqa: E731
        return (f"{'':12}{'real':>8}{'model':>8}\nto Jupiter  {O.distance_to_jupiter(self.x[i])[0] * au:7.2f} {O.distance_to_jupiter(self.m[i])[0] * au:7.2f} au"
                f"\nP / P_J     {f(self.p[i]):>7} {f(self.q[i]):>7}")

    def _draw_plot(self):
        p = self.plot
        p.clear()
        p.addLegend(offset=(-10, 10))
        for v, n in ((1.5, "3 : 2, outside"), (2 / 3, "2 : 3, inside")):
            p.addLine(y=v, pen=pen((148, 163, 184), 1.2, "dash"), label=n, labelOpts=dict(position=0.04, color=(148, 163, 184), anchors=[(0, 1), (0, 1)]))
        for v, c, n in ((self.p, REAL, "Real"), (self.q, MODEL, "Three-body problem")):
            p.plot(self.y, np.where(v < 2.6, v, np.nan), pen=pen(c, 2.2), name=n, connect="finite")
        self.now = p.addLine(x=self.y[0], pen=pen((240, 244, 250), 1.2))
        p.setYRange(0.4, 2.4)
        p.setXRange(*O.SPAN)

    def _mark(self, i):
        if self.now is not None and self._shown is not None:
            self.now.setValue(self.y[min(i, len(self.y) - 1)])


def text_html(d, theme):
    T = Text(theme)
    r, m, L = d["real"], d["model"], d["lagrange"]
    T.title("Comet 39P/Oterma, thrown in and out by Jupiter")
    T.par("Until 1937 this comet went round the Sun outside the orbit of Jupiter. Then it passed close to Jupiter and came onto an orbit inside. In 1963 it passed "
          "again and went out. No engine was needed, only the gravity of the Sun and of Jupiter. The same is possible for a spacecraft.")
    T.head("What happened", more=False)
    date = lambda y: O.date_of(y)                                                                    # noqa: E731
    cell = "<td style='padding:2px 14px 2px 0;'>"
    rows = [("First passage", *(date(q["passages"][0][0]) for q in (r, m))), ("&nbsp; distance from Jupiter [au]", *(f"{q['distance_au'][0]:.3f}" for q in (r, m))),
            ("Second passage", *(date(q["passages"][1][0]) for q in (r, m))), ("&nbsp; distance from Jupiter [au]", *(f"{q['distance_au'][1]:.3f}" for q in (r, m))),
            ("P / P of Jupiter before", *(f"{q['before']:.3f}" for q in (r, m))), ("&nbsp; between", *(f"{q['between']:.3f}" for q in (r, m))),
            ("&nbsp; after", *(f"{q['after']:.3f}" for q in (r, m)))]
    T.out.append(f"<table style='margin:4px 0 8px 0;'><tr>{cell}</td>{cell}<b>Real</b></td>{cell}<b>Three-body problem</b></td></tr>"
                 + "".join("<tr>" + "".join(f"{cell}{q}</td>" for q in row) + "</tr>" for row in rows) + "</table>")
    T.par("Between the passages the period is two thirds of that of Jupiter: the comet goes round three times while Jupiter goes round twice. Before, it was close to "
          "three halves: two turns for three of Jupiter. Such simple ratios are called <b>resonances</b>. After 1963 the ratio is a little higher, near 5 : 3.")
    T.head("The three-body problem")
    T.par("Take only the Sun, Jupiter on a circle, and the comet, which attracts nobody. Seen in a frame that turns with Jupiter, both stand still. With the "
          "distance between them as unit of length and the period of Jupiter divided by $2\\pi$ as unit of time:")
    T.eq(r"\ddot{x}-2\dot{y}=\frac{\partial\Omega}{\partial x}\,,\qquad \ddot{y}+2\dot{x}=\frac{\partial\Omega}{\partial y}\,,\qquad \ddot{z}=\frac{\partial\Omega}{\partial z}")
    T.eq(rf"\Omega=\frac{{x^2+y^2}}{{2}}+\frac{{1-\mu}}{{r_1}}+\frac{{\mu}}{{r_2}}\,,\qquad \mu=\frac{{m_{{\mathrm{{J}}}}}}{{m_\odot+m_{{\mathrm{{J}}}}}}={number(O.model().mu, 7)}")
    T.head("Why it can pass")
    T.par("The motion keeps one number, the Jacobi constant:")
    T.eq(r"C=2\,\Omega-(\dot{x}^2+\dot{y}^2+\dot{z}^2)")
    T.par("The last term cannot be negative, so the comet can only be where $2\\,\\Omega\\geq C$. The grey line in the right picture is the edge. A gate opens at L1 if $C$ is below its "
          "value there, and at L2 in the same way:")
    c = m["C"][1]
    T.eq(rf"C_{{\mathrm{{L1}}}}={number(L['L1'], 4)}\,,\qquad C_{{\mathrm{{L2}}}}={number(L['L2'], 4)}\,,\qquad C_{{\mathrm{{L3}}}}={number(L['L3'], 4)}\,,\qquad C={number(c, 4)}")
    T.par("Here $C$ is below the first two and above the third. Both gates next to Jupiter are open, just wide enough. On the far side of the Sun the way is closed.")
    T.head("The same number before and after")
    T.par("Far from Jupiter, $C$ can be written with the orbit about the Sun. This is Tisserand's parameter, with $a$ in units of Jupiter's orbit and $i$ measured from its plane:")
    T.eq(r"C\approx\frac{1}{a}+2\cos i\,\sqrt{a\,(1-e^2)}")
    rows = []
    for y in (1920.0, 1950.0, 1975.0):
        e = O.elements(y)
        rows.append(rf"{y:.0f}:\quad&\frac{{1}}{{{number(e['a'], 4)}}}+2\cos{number(np.degrees(e['i']), 2)}^\circ\sqrt{{{number(e['a'], 4)}\,(1-{number(e['e'], 3)}^2)}}={number(e['T'], 3)}")
    T.lines(rows)
    T.par(f"Three very different orbits, nearly the same number. For the real comet it is not exactly constant (between {r['C'][0]:.2f} and {r['C'][2]:.2f} over these years), because Jupiter "
          "moves on an ellipse and the other planets pull as well.")
    T.head("Which paths go through")
    T.par("An open gate is not enough. In each gate there is an unstable periodic orbit, drawn in white. The paths that approach it form a tube, and so do the paths that leave it. "
          "A comet <b>inside</b> the tube goes through the gate; outside it turns back. Switch on the tubes: green ones lead into a gate, red ones come out. "
          "The tubes drawn lie in the plane of Jupiter's orbit; the comet leaves that plane by a few degrees, so in the picture the match is only close.")
    T.head("How good is the model?")
    g = d["gap"]
    T.par(f"The orange path is one single trajectory of the three-body problem. Its start was fitted to the real path of 1915 to 1984. Over {O.SPAN[0]:.0f} to {O.SPAN[1]:.0f} the two are "
          f"{g['rms'] * O.model().lstar / 149597870.7:.2f} au apart on average (root mean square), on a path several au wide. The passages come out at the right side of Jupiter and within months of the real dates. "
          "The model is therefore good enough to explain the event, not to predict the comet: for that the ellipse of Jupiter and the other planets are needed.")
    T.par("The comet was discovered in 1943. JPL computes the earlier path backwards from the observations.")
    T.par(f"<i>Sources: {SOURCES}</i>")
    return T.html()
