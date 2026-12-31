"""An orbit of the CR3BP flown with the real motion of the bodies, in 3D: the tab, and its inputs for the card on the left."""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from .. import workflows as S
from ..constants import RADIUS
from .common import _button, _date_edit, _group, _ispin
from .theme import BODY_COLORS
from .views import Animation

IDEAL, REAL = (90, 200, 255), (255, 150, 80)


def ephemeris_theory(r, theme):
    """From the CR3BP to the ephemeris, for the Theory panel; with the numbers of the result when there is one."""
    from .frames_text import Text
    T = Text(theme)
    T.head("From the CR3BP to the real bodies", False)
    T.par("The CR3BP keeps the two bodies on circles and has no other mass. In the ephemeris model the bodies are where the ephemerides say, and those that matter in this system pull. "
          "In axes that do not turn, with the larger body (or the planet of the moons) at the origin:")
    T.eq(r"\ddot{\mathbf{r}}=-\frac{\mu_0}{r^3}\,\mathbf{r}-\sum_k\mu_k\left(\frac{\mathbf{r}-\mathbf{r}_k(t)}{|\mathbf{r}-\mathbf{r}_k(t)|^3}+\frac{\mathbf{r}_k(t)}{r_k(t)^3}\right)")
    T.par("The last term is there because the origin falls towards the other bodies too. For Jupiter, Saturn and Neptune the flattening of the planet is added. "
          "The motion depends on the date now, so an orbit cannot close exactly: the aim is a path without gaps that stays near the periodic orbit.")
    T.head("1. Each point of the orbit gets a date and a place")
    T.par("The orbit is cut into $n$ points $\\boldsymbol{\\rho}_i$ at the times $\\tau_i$. At the date $t_i=t_0+\\tau_i\\,TU$ the two bodies are a distance $d$ apart, and the matrix "
          "$\\mathbf{C}$ holds the axes along their line, in their plane and normal to it:")
    T.eq(r"\mathbf{r}_i=\mathbf{r}_{\mathrm{bary}}+d\,\mathbf{C}\,\boldsymbol{\rho}_i")
    T.eq(r"\mathbf{v}_i=\dot{\mathbf{r}}_{\mathrm{bary}}+\dot{d}\,\mathbf{C}\,\boldsymbol{\rho}_i+d\,\dot{\mathbf{C}}\,\boldsymbol{\rho}_i+d\,\dot{\theta}\,\mathbf{C}\,\boldsymbol{\rho}'_i")
    T.par("$\\dot{d}$ is there because the real orbit of the smaller body is an ellipse, and $\\dot{\\theta}$ is how fast it turns.")
    T.head("2. The gaps")
    T.par("Each point is flown for a time $T_i$ in the ephemeris model, which gives $\\boldsymbol{\\varphi}(\\mathbf{x}_i,t_i,T_i)$. It should be the next point, at the right time:")
    T.eq(r"\mathbf{F}_i=\begin{pmatrix}\boldsymbol{\varphi}(\mathbf{x}_i,t_i,T_i)-\mathbf{x}_{i+1}\\t_i+T_i-t_{i+1}\end{pmatrix}=\mathbf{0}")
    T.head("3. Newton's method for all arcs together")
    T.par("The unknowns are all states, durations and dates; only the first date is fixed. The state transition matrix $\\Phi_i$ says how the end of an arc follows its start:")
    T.eq(r"\delta\boldsymbol{\varphi}=\Phi_i\,\delta\mathbf{x}_i+\mathbf{f}(t_i+T_i)\,\delta T_i+\left(\mathbf{f}(t_i+T_i)-\Phi_i\,\mathbf{f}(t_i)\right)\delta t_i")
    T.par("There are eight unknowns and seven conditions for each arc, so many paths are possible. The smallest change keeps the path near the CR3BP orbit:")
    T.eq(r"\delta\mathbf{X}=-J^{T}\left(JJ^{T}\right)^{-1}\mathbf{F}")
    T.par("If this does not converge, the masses of the bodies that the CR3BP does not have grow from 0 to their real values in four steps.")
    if r is not None:
        n = len(r["patches"]["days"])
        T.head("With your numbers")
        T.par(f"{n} arcs of {float(np.mean(r['patches']['days'])):.2f} days on average: {8 * n - 1} unknowns and {7 * (n - 1)} conditions. After {r['iterations']} steps the "
              f"largest gap is {r['gap_km'] * 1e6:.3g} mm. The path stays within {r['max_dev_km']:,.0f} km of the CR3BP orbit, measured in the turning frame with distances "
              "divided by the distance of the two bodies.")
    T.head("Sources")
    T.par("Pavlak, Ph.D. thesis, Purdue (2013), on multiple shooting in ephemeris models. Park et al., The JPL Planetary and Lunar Ephemerides DE440 and DE441, Astron. J. 161 (2021). "
          "Lainey and co-workers, NOE-5 (moons of Jupiter); JPL Horizons for the other moons.")
    return T.html()


class EphemerisView(Animation):
    """Turning frame (distances divided by that of the two bodies, so that both stand still) or fixed directions about the
    larger body, with the smaller one on its real orbit."""

    def __init__(self, button, text, date="2030-01-01", revs=3, revs_max=10, more=()):
        super().__init__()
        self.empty = text
        self.r = None
        self.frame = QtWidgets.QComboBox()
        self.frame.addItems(["Turning frame", "Fixed directions"])
        self.frame.setToolTip("Turning frame: both bodies stand still, and distances are divided by theirs. "
                              "Fixed directions: the smaller body moves on its real orbit about the larger one.")
        self.frame.currentIndexChanged.connect(lambda *_: self.draw())
        self.time_bar.layout().insertWidget(0, self.frame)
        self.date = _date_edit(date)
        self.revs = _ispin(revs, 1, revs_max)
        self.go = _button(button, primary=True)
        self.info_text = QtWidgets.QLabel(text)
        self.info_text.setWordWrap(True)
        self.info_text.setObjectName("hint")
        from .background import EPHEMERIS
        about = QtWidgets.QLabel(EPHEMERIS)
        about.setObjectName("background")
        about.setWordWrap(True)
        self.group = _group("Real ephemeris", [about, ("From", self.date), ("Periods", self.revs), *more, self.go, self.info_text])
        self.clear()

    def clear(self, text=None):
        self.r = None
        self.stop()
        self.t = None
        self.scene.begin(1.0, grid=False)
        self.overlay.hide()
        self.info_text.setText(text or self.empty)
        self._write()
        self.time_bar.hide()

    def show_result(self, r, text, rows):
        self.info_text.setText(text)
        self.rows = rows
        self.r = r if "synodic" in r else None
        self._write()
        self.draw()

    def _write(self):
        if getattr(self, "text", None) is not None:
            from .theme import current_theme
            self.text.set_math(lambda: ephemeris_theory(self.r, current_theme()))

    def explain(self, text):
        """The part of the Theory panel for this tab."""
        self.text = text
        text.first = True                                      # before the equations of the CR3BP
        self._write()

    def result_rows(self):
        return self.rows if self.r is not None else []

    def _radius(self, name, lstar, extent, nearest):
        """True radius, or one that can be seen, but never larger than the closest pass."""
        true = RADIUS.get(name, 0.0) / lstar
        return max(true, min(0.024 * extent, 0.75 * nearest))

    def draw(self):
        r = self.r
        if r is None:
            return
        m = r["model"]
        names = [p.title() for p in m.primaries]
        t = np.asarray(r["t"]) - r["t"][0]
        turning = self.frame.currentIndex() == 0
        colors = [BODY_COLORS.get(p, (200, 200, 205)) for p in m.primaries]
        if turning:
            P, ideal = np.asarray(r["synodic"])[:, :3], np.asarray(r["cr3bp"])[:, :3]
            at = [np.array([-m.mu, 0, 0]), np.array([1 - m.mu, 0, 0])]
        else:
            z = np.cross(r["companion"][0], r["companion"][min(40, len(t) - 1)])     # the page is the plane of the orbit
            z /= np.linalg.norm(z)
            x = np.asarray(r["companion"][0]) / np.linalg.norm(r["companion"][0])
            Q = np.column_stack([x, np.cross(z, x), z])
            P, c = np.asarray(r["inertial"]) @ Q / m.lstar, np.asarray(r["companion"]) @ Q / m.lstar
            ideal, at = None, [np.zeros(3), c]
        near = [float(np.linalg.norm(P - q, axis=1).min()) for q in at]
        box = [P] + ([ideal] if turning else []) + [np.atleast_2d(q) for q, d in zip(at, near) if d < 1.5 * np.ptp(P, axis=0).max()]
        box = np.vstack(box)
        ext = 0.5 * float(np.ptp(box, axis=0).max())
        bodies = [dict(name=n, body=p, pos=q, color=col, sphere=self._radius(p, m.lstar, ext, d), label_offset=0.05 * ext)
                  for n, p, q, col, d in zip(names, m.primaries, at, colors, near)]

        def static(s):
            if turning:
                s.line(ideal, IDEAL, 2.0, 0.9)
                for n, q in m.lagrange_points().items():
                    if np.linalg.norm(q - box.mean(0)) < 1.6 * ext:
                        s.points(q, (255, 90, 200), 5)
                        s.label(q + [0, 0, 0.03 * ext], n, (255, 150, 220))
            else:
                s.line(at[1], colors[1], 1.2, 0.5)
            s.line(P, REAL, 1.0, 0.35)

        def info(i):
            rows = [S.mjd2000_to_date(r["t"][i])[:16].replace("T", " "), f"day {t[i]:,.1f} of {t[-1]:,.1f}"]
            pos = np.asarray(r["inertial"][i])
            for n, p, q in zip(names, m.primaries, (np.zeros(3), np.asarray(r["companion"][i]))):
                rows.append(f"{n:9s} altitude {np.linalg.norm(pos - q) - RADIUS.get(p, 0.0):13,.0f} km")
            return "\n".join(rows)
        day = t[-1] / 40.0
        self.time_bar.show()
        self.load(t, P, bodies, static=static, extent=ext, info=info, grid=False, fmt_time=lambda q: f"day {q:,.1f}",
                  speeds=(("Slow", day / 2), ("Normal", day), ("Fast", 3 * day)), speed_index=1, trail_color=REAL,
                  trail=t[-1] / r["revs"] * 0.5, fit=box)
        self.scene.set_legend(([(IDEAL, "orbit of the CR3BP")] if turning else [(colors[1], f"path of {names[1]}")])
                              + [(REAL, "with the real bodies")])
