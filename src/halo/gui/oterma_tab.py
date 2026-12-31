"""Solar System atlas, comet Oterma: its close approaches to Jupiter in the heliocentric inertial frame and in the Sun-Jupiter synodic frame."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import oterma as O
from .frames_text import Text, number
from .theme import current_theme
from .views import Animation, pen, plot2d, zero_velocity_lines

REAL, MODEL, JUP, SUN = (90, 180, 255), (255, 180, 80), (224, 184, 133), (255, 214, 96)
GATE, STABLE, UNSTABLE, WALL = (235, 235, 245), (95, 225, 150), (255, 110, 110), (120, 135, 165)
SOURCES = ("Koon, Lo, Marsden and Ross, Heteroclinic connections between periodic orbits and resonance transitions in celestial mechanics, Chaos 10 (2000), pages 427 to 469 (sections and equations of the authors' version). "
           "Murray and Dermott, Solar System Dynamics (2000), section 3.4. Parker and Anderson, Low-Energy Lunar Trajectory Design (2013), section 2.5.1. "
           "Trajectory of the comet: JPL Horizons, 39P. Position of the Jupiter system barycentre: JPL DE440. Discovery and observations: JPL Small-Body Database, 39P.")


class OtermaTab(QtWidgets.QWidget):
    """Two synchronised views: the heliocentric inertial frame and the Sun-Jupiter synodic frame. The text is in the Theory panel."""

    def __init__(self, page):
        super().__init__(page)
        self.page, self._shown = page, None
        self.model = QtWidgets.QCheckBox("CR3BP trajectory")
        self.model.setToolTip("Trajectory of the Sun–Jupiter circular restricted three-body problem, fitted to the trajectory of JPL Horizons")
        self.model.setChecked(True)
        self.tubes = QtWidgets.QCheckBox("Manifolds at L1 and L2")
        self.tubes.setToolTip("Shown in the synodic frame. Green: stable manifolds of the Lyapunov orbits. Red: unstable manifolds. Only the branches directed away from Jupiter are shown.")
        top = QtWidgets.QHBoxLayout()
        top.setContentsMargins(6, 4, 6, 0)
        for w in (self.model, self.tubes):
            top.addWidget(w)
        top.addStretch(1)
        self.sun, self.anim = Animation(), Animation()
        self.sun.follow(self.anim)
        self.plot = plot2d("Orbital period of the comet relative to that of Jupiter", "year", "P / P_J")
        self.now = None
        self.text = page.live_text(self, diagram="manifold")
        self.text.first = True
        self.pair = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        for name, w in (("Heliocentric inertial frame", self.sun), ("Sun–Jupiter synodic frame", self.anim)):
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
        legend = [(REAL, "Comet, JPL Horizons")]
        if fitted:
            s.line(b, MODEL, 1.4, 0.55)
            legend.append((MODEL, "Comet, CR3BP"))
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
            legend += [(WALL, "Zero-velocity curves"), (GATE, "Lyapunov orbits about L1 and L2")]
            if self.tubes.isChecked():
                legend += [(STABLE, "Stable manifolds"), (UNSTABLE, "Unstable manifolds")]
        else:
            s.line(jup[self.y < O.SPAN[0] + 11.9], JUP, 1.2, 0.5)
            legend = []                                    # the colours are those of the synodic view
        s.set_legend(legend)

    def _info(self, i):
        self._mark(i)
        au = O.model().lstar / 149597870.7
        f = lambda v: f"{v:.2f}" if v < 9.95 else "–"                              # noqa: E731
        return (f"{'':12}{'JPL':>8}{'CR3BP':>8}\nto Jupiter  {O.distance_to_jupiter(self.x[i])[0] * au:7.2f} {O.distance_to_jupiter(self.m[i])[0] * au:7.2f} au"
                f"\nP / P_J     {f(self.p[i]):>7} {f(self.q[i]):>7}")

    def _draw_plot(self):
        p = self.plot
        p.clear()
        p.addLegend(offset=(-10, 10))
        for v, n in ((1.5, "exterior 2:3 resonance"), (2 / 3, "interior 3:2 resonance")):
            p.addLine(y=v, pen=pen((148, 163, 184), 1.2, "dash"), label=n, labelOpts=dict(position=0.04, color=(148, 163, 184), anchors=[(0, 1), (0, 1)]))
        for v, c, n in ((self.p, REAL, "JPL Horizons"), (self.q, MODEL, "CR3BP")):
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
    T.title("Resonance transition of comet 39P/Oterma")
    T.par("Comet 39P/Oterma moved about the Sun outside the orbit of Jupiter until 1937. A close approach to Jupiter in that year transferred it to an orbit inside the orbit of Jupiter, and a second close approach in 1963 returned it to an exterior orbit. "
          "This page compares the trajectory of the comet from JPL Horizons with a trajectory of the circular restricted three-body problem (CR3BP) of the Sun and Jupiter. The explanation by invariant manifolds follows Koon et al. (2000). "
          "Its authors also propose the same mechanism for the design of spacecraft trajectories with small manoeuvres (Sects. 1.2 and 6 there).")
    T.head("Close approaches and orbital periods", more=False)
    date = lambda y: O.date_of(y)                                                                    # noqa: E731
    cell = "<td style='padding:2px 14px 2px 0;'>"
    rows = [("First close approach", *(date(q["passages"][0][0]) for q in (r, m))), ("&nbsp; distance from Jupiter [au]", *(f"{q['distance_au'][0]:.3f}" for q in (r, m))),
            ("Second close approach", *(date(q["passages"][1][0]) for q in (r, m))), ("&nbsp; distance from Jupiter [au]", *(f"{q['distance_au'][1]:.3f}" for q in (r, m))),
            ("<i>P</i> / <i>P</i><sub>J</sub> before the first", *(f"{q['before']:.3f}" for q in (r, m))), ("&nbsp; between the two", *(f"{q['between']:.3f}" for q in (r, m))),
            ("&nbsp; after the second", *(f"{q['after']:.3f}" for q in (r, m)))]
    T.out.append(f"<table style='margin:4px 0 8px 0;'><tr>{cell}</td>{cell}<b>JPL Horizons</b></td>{cell}<b>CR3BP</b></td></tr>"
                 + "".join("<tr>" + "".join(f"{cell}{q}</td>" for q in row) + "</tr>" for row in rows) + "</table>")
    T.par("Here $P$ is the period of the osculating heliocentric orbit of the comet and $P_{\\mathrm{J}}$ the orbital period of Jupiter. Each value of $P/P_{\\mathrm{J}}$ is the median over the respective interval.")
    T.par("Ratios of small integers between the two periods are called mean-motion <b>resonances</b>. In the notation of Koon et al. (2000, Sect. 1.1), the first number counts the revolutions of the comet and the second those of Jupiter. "
          "Before 1937 the comet was near the exterior 2:3 resonance, with $P/P_{\\mathrm{J}}\\approx3/2$. Between the close approaches it was in the interior 3:2 resonance, with $P/P_{\\mathrm{J}}\\approx2/3$. After 1963 the ratio is slightly larger than 3/2 (Sect. 5.3 there).")
    T.head("Equations of motion")
    T.par("In the CR3BP, the Sun and Jupiter move on circular orbits about their barycentre, and the mass of the comet is neglected. In the rotating frame with the origin at the barycentre and the $x$ axis from the Sun to Jupiter, both primaries are at rest. "
          "The unit of length is the distance between the primaries, and the unit of time is the period of Jupiter divided by $2\\pi$. The equations of motion are (Parker and Anderson 2013, Eqs. 2.1 to 2.3)")
    T.eq(r"\ddot{x}-2\dot{y}=\frac{\partial\Omega}{\partial x}\,,\qquad \ddot{y}+2\dot{x}=\frac{\partial\Omega}{\partial y}\,,\qquad \ddot{z}=\frac{\partial\Omega}{\partial z}")
    T.eq(rf"\Omega=\frac{{x^2+y^2}}{{2}}+\frac{{1-\mu}}{{r_1}}+\frac{{\mu}}{{r_2}}\,,\qquad \mu=\frac{{m_{{\mathrm{{J}}}}}}{{m_\odot+m_{{\mathrm{{J}}}}}}={number(O.model().mu, 7)}")
    T.par("where $r_1$ and $r_2$ are the distances of the comet from the Sun and from Jupiter. Koon et al. (2000, Eq. 2.4) give the planar form with the additional constant $\\mu(1-\\mu)/2$ in $\\Omega$, which does not change the equations of motion.")
    T.head("Zero-velocity curves and neck regions")
    T.par("The equations of motion have a first integral, the Jacobi constant (Parker and Anderson 2013, Eqs. 2.6 to 2.8)")
    T.eq(r"C=2\,\Omega-(\dot{x}^2+\dot{y}^2+\dot{z}^2)")
    T.par("Since the square of the velocity cannot be negative, the motion is restricted to the region $2\\,\\Omega\\geq C$. Its boundary in the orbital plane of Jupiter, the zero-velocity curves, is shown in grey in the synodic frame. "
          "If $C$ is smaller than its value at a collinear libration point, the region is open in the neighbourhood of this point, which Koon et al. (2000, Sect. 1.3) call a neck region. The values at the three points and along the trajectory are")
    c = m["C"][1]
    T.eq(rf"C_{{\mathrm{{L1}}}}={number(L['L1'], 4)}\,,\qquad C_{{\mathrm{{L2}}}}={number(L['L2'], 4)}\,,\qquad C_{{\mathrm{{L3}}}}={number(L['L3'], 4)}\,,\qquad C={number(c, 4)}")
    T.par("where $C$ is the Jacobi constant of the fitted CR3BP trajectory. It is smaller than the values at L1 and L2 and larger than the value at L3. Transit is therefore possible through the neck regions at L1 and L2, whereas the region at L3 is closed.")
    T.head("Tisserand relation")
    T.par("At a large distance from Jupiter, and with the terms of order $\\mu$ neglected, the Jacobi constant can be expressed by the osculating heliocentric elements of the comet (Murray and Dermott 2000, Eqs. 3.45 and 3.46):")
    T.eq(r"C\approx\frac{1}{a}+2\cos i\,\sqrt{a\,(1-e^2)}")
    T.par("Here $a$ is the semi-major axis in units of the distance between the Sun and Jupiter, $e$ is the eccentricity, and $i$ is the inclination with respect to the orbital plane of Jupiter. The elements from JPL Horizons in three years yield")
    rows = []
    for y in (1920.0, 1950.0, 1975.0):
        e = O.elements(y)
        rows.append(rf"{y:.0f}:\quad&\frac{{1}}{{{number(e['a'], 4)}}}+2\cos{number(np.degrees(e['i']), 2)}^\circ\sqrt{{{number(e['a'], 4)}\,(1-{number(e['e'], 3)}^2)}}={number(e['T'], 3)}")
    T.lines(rows)
    T.par(f"The semi-major axis changes considerably between these years, whereas the Tisserand parameter remains nearly constant. The Jacobi constant evaluated along the trajectory from JPL Horizons varies between {r['C'][0]:.2f} and {r['C'][2]:.2f} in the interval shown, because Jupiter "
          "moves on an eccentric orbit and the other planets perturb the comet.")
    T.head("Transit through the neck regions")
    T.par("An open neck region is a necessary condition for transit but not a sufficient one. For values of $C$ slightly below that of the libration point, each neck region contains an unstable periodic orbit, the Lyapunov orbit, which is shown in white. "
          "Its stable and unstable manifolds consist of the trajectories that approach the orbit for $t\\rightarrow\\infty$ and for $t\\rightarrow-\\infty$. In the planar problem they are two-dimensional tubes in the three-dimensional energy surface. "
          "They separate two types of motion: trajectories <b>inside</b> a tube pass through the neck region, and trajectories outside return to the region from which they came (Koon et al. 2000, Sect. 2.3).")
    T.par("The option Manifolds at L1 and L2 displays the stable manifolds in green and the unstable manifolds in red, for the Jacobi constant of the fitted trajectory. They are computed in the planar problem. "
          "The orbit of the comet is inclined by a few degrees with respect to the orbital plane of Jupiter, so that the comparison in the figure is only approximate.")
    T.head("Accuracy of the model")
    g = d["gap"]
    T.par(f"The CR3BP solution is a single trajectory without discontinuities. Its state at the epoch {O.fit()['epoch']:.0f} was determined by a least-squares fit to the positions from JPL Horizons between 1915 and 1984, expressed in the synodic frame. "
          f"Over the interval from {O.SPAN[0]:.0f} to {O.SPAN[1]:.0f}, the root mean square of the distance between the two trajectories is {g['rms'] * O.model().lstar / 149597870.7:.2f} au. "
          "The CR3BP reproduces both close approaches and the sequence of the resonances. It is not suitable for the prediction of the position of the comet, which requires the eccentric orbit of Jupiter and the attraction of the other planets.")
    T.par("The comet was discovered on 8 April 1943, and the orbit solution of JPL uses observations from 1942 onwards (JPL Small-Body Database). The trajectory before 1942 therefore results from a numerical integration backwards in time.")
    T.par(f"<i>Sources: {SOURCES}</i>")
    return T.html()
