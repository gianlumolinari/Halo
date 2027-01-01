"""An orbit of the CR3BP corrected in the ephemeris model, in 3D: the tab, and its inputs for the card on the left."""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from .. import workflows as S
from ..constants import RADIUS
from .common import _button, _date_edit, _group, _ispin
from .theme import BODY_COLORS
from .views import Animation

IDEAL, REAL = (40, 215, 255), (255, 140, 30)


def ephemeris_theory(r, theme):
    """The transition from the CR3BP to the ephemeris model, for the Theory panel; with the numbers of the result when there is one."""
    from .frames_text import Text
    T = Text(theme)
    T.head("Transition from the CR3BP to the ephemeris model", False)
    T.par(r"In the CR3BP the primaries move on circular orbits and no other body acts on the spacecraft. In the ephemeris model the positions $\mathbf{r}_k(t)$ of the primaries and of the "
          "perturbing bodies are taken from an ephemeris, DE440 for the Sun, the planets and the Moon, and every body is a point mass. Relative to the central body, with the gravitational "
          r"parameter $\mu_0$ and in a non-rotating frame, the equation of motion is ([1], equation 2.43)")
    T.eq(r"\ddot{\mathbf{r}}=-\frac{\mu_0}{r^3}\,\mathbf{r}-\sum_k\mu_k\left(\frac{\mathbf{r}-\mathbf{r}_k(t)}{|\mathbf{r}-\mathbf{r}_k(t)|^3}+\frac{\mathbf{r}_k(t)}{r_k(t)^3}\right)")
    T.par("The second term in the parentheses is the acceleration of the central body, which is the origin of the frame. For Jupiter, Saturn and Neptune the acceleration due to the zonal harmonic "
          "$J_2$ of the planet is added. The vector field depends explicitly on time, so that periodic orbits of the CR3BP do not persist in general. The objective is a trajectory that is "
          "continuous in position and velocity and remains close to the periodic orbit over a finite number of revolutions.")
    T.head("1. Initial approximation in the rotating–pulsating frame")
    T.par(r"The periodic orbit is sampled at the states $(\boldsymbol{\rho}_i,\boldsymbol{\rho}'_i)$ at the nondimensional times $\tau_i$, which correspond to the epochs $t_i=t_0+\tau_i\,TU$. "
          r"Here $TU$ is the inverse of the mean motion of the primaries. For the Earth and the Moon it is 4.348 days, from the mean sidereal month of 27.321661 days ([3], p. 257), whereas the unit of time "
          r"that belongs to the unit of length of the CR3BP is 4.433 days. Of three values compared for an $L_2$ halo orbit in [4], section 5.3, the former gives the trajectory nearest to the periodic orbit. "
          r"Let $d$ be the instantaneous distance of the primaries, $\mathbf{b}$ the position of their barycentre, and $\mathbf{C}$ the matrix whose columns are the unit vectors along the line of the "
          "primaries, normal to it in their instantaneous orbital plane, and along their orbital angular momentum. The position in the non-rotating frame is ([2], equations 1 to 3)")
    T.eq(r"\mathbf{r}_i=\mathbf{b}+d\,\mathbf{C}\,\boldsymbol{\rho}_i")
    T.par(r"Differentiation with respect to time yields the velocity. The nondimensional velocity is scaled by the instantaneous angular rate $\dot{\theta}=|\mathbf{R}\times\mathbf{V}|/d^2$ of the "
          r"primaries ([1], equation 2.58), where $\mathbf{R}$ and $\mathbf{V}$ are the position and the velocity of the smaller primary relative to the larger one:")
    T.eq(r"\mathbf{v}_i=\dot{\mathbf{b}}+\dot{d}\,\mathbf{C}\,\boldsymbol{\rho}_i+d\,\dot{\mathbf{C}}\,\boldsymbol{\rho}_i+d\,\dot{\theta}\,\mathbf{C}\,\boldsymbol{\rho}'_i")
    T.par(r"The term with $\dot{d}$ accounts for the eccentricity of the relative orbit of the primaries. It is absent from the transformation in [1], equations 2.59 to 2.62.")
    T.head("2. Multiple shooting with variable epochs")
    T.par(r"The unknowns are the states $\mathbf{x}_i$, the durations $T_i$ and the epochs $t_i$ of all arcs. Let $\boldsymbol{\varphi}(\mathbf{x}_i,t_i,T_i)$ be the state after numerical integration over "
          "the duration $T_i$. Continuity in position, velocity and time requires ([1], equation 3.47)")
    T.eq(r"\mathbf{F}_i=\begin{pmatrix}\boldsymbol{\varphi}(\mathbf{x}_i,t_i,T_i)-\mathbf{x}_{i+1}\\t_i+T_i-t_{i+1}\end{pmatrix}=\mathbf{0}")
    T.par(r"The Jacobian matrix $J$ of these constraints consists of the state transition matrices $\Phi_i$ and of the partial derivatives with respect to the duration and the epoch ([1], equations 3.48 "
          r"and 3.49). With the vector field $\mathbf{f}$, evaluated on the arc, the variation of the final state of an arc is")
    T.eq(r"\delta\boldsymbol{\varphi}=\Phi_i\,\delta\mathbf{x}_i+\mathbf{f}(t_i+T_i)\,\delta T_i+\left(\mathbf{f}(t_i+T_i)-\Phi_i\,\mathbf{f}(t_i)\right)\delta t_i")
    T.par("The last coefficient follows from the differentiation of the solution with respect to its initial time at constant duration. In [1], equations 3.35 to 3.42, the same derivative is obtained by "
          "the integration of an additional differential equation. Equations 3.48 and 3.49 of [1] print this block with a minus sign, whereas the differentiation of equation 3.47 yields the positive sign used here.")
    T.head("3. Minimum-norm correction")
    T.par("The number of unknowns exceeds the number of constraints, and the solution is therefore not unique. Each iteration of Newton's method applies the correction of minimum norm, which leads to a "
          "solution in the neighbourhood of the initial approximation ([1], equation 3.12):")
    T.eq(r"\delta\mathbf{X}=-J^{T}\left(JJ^{T}\right)^{-1}\mathbf{F}")
    T.head("4. Homotopy in the masses of the perturbing bodies")
    T.par(r"If the iteration does not converge, a sequence of intermediate models is used. Let $\mathbf{f}_0$ be the vector field with the attraction of the two primaries alone and $\mathbf{f}_1$ that with all "
          "bodies. The linear homotopy between the two is ([5], equations 11 and 12)")
    T.eq(r"\mathbf{f}_\varepsilon=(1-\varepsilon)\,\mathbf{f}_0+\varepsilon\,\mathbf{f}_1\,,\qquad \varepsilon=0,\ \frac{1}{4},\ \frac{1}{2},\ \frac{3}{4},\ 1")
    T.par(r"Since the equation of motion is linear in the gravitational parameters, this corresponds to the factor $\varepsilon$ in front of $\mu_k$ for all bodies other than the primaries. The problem is solved for "
          r"each value of $\varepsilon$, and the solution is the initial approximation for the next value. Only the solution for $\varepsilon=1$ is a trajectory of the ephemeris model. The primaries follow the "
          r"ephemeris for every value of $\varepsilon$.")
    if r is not None:
        n = len(r["patches"]["days"])
        T.head("Numerical values of this solution")
        T.par(f"The solution consists of {n} arcs with a mean duration of {float(np.mean(r['patches']['days'])):.2f} days, which corresponds to {8 * n - 1} unknowns, with the first epoch fixed, and "
              f"{7 * (n - 1)} constraints. After {r['iterations']} iterations the largest position defect between consecutive arcs is {r['gap_km'] * 1e6:.3g} mm. The maximum distance from the CR3BP orbit "
              f"is {r['max_dev_km']:,.0f} km, measured in the rotating–pulsating frame, in which lengths are scaled by the instantaneous distance of the primaries. The result holds for this time "
              "interval only and does not imply stability over longer times.")
    T.head("Sources")
    T.par("[1] T. A. Pavlak, Trajectory design and orbit maintenance strategies in multi-body dynamical regimes, Ph.D. thesis, Purdue University (2013).")
    T.par("[2] D. A. Dei Tos and F. Topputo, Trajectory refinement of three-body orbits in the real solar system model, Adv. Space Res. 59 (2017), 2117–2132.")
    T.par("[3] K. F. Wakker, Fundamentals of Astrodynamics, Delft University of Technology (2015).")
    T.par("[4] R. R. Sanaga, B. Park and K. C. Howell, Systematic numerical transitions of cislunar trajectories across dynamical models, J. Astronaut. Sci. 73 (2026), 10.")
    T.par("[5] N. Bradley and R. P. Russell, A continuation method for converting trajectories from patched conics to full gravity models, J. Astronaut. Sci. 61 (2014), 227–254.")
    T.par("Ephemerides: R. S. Park et al., The JPL planetary and lunar ephemerides DE440 and DE441, Astron. J. 161 (2021), 105; V. Lainey et al., NOE-5, for the moons of Jupiter; "
          "JPL Horizons for the other moons.")
    return T.html()


class EphemerisView(Animation):
    """Rotating frame (lengths scaled by the instantaneous distance of the primaries, which are at rest) or inertial frame about the
    larger primary, with the smaller one on its orbit from the ephemeris."""

    def __init__(self, button, text, date="2030-01-01", revs=3, revs_max=10, more=()):
        super().__init__()
        self.empty = text
        self.r = None
        self.frame = QtWidgets.QComboBox()
        self.frame.addItems(["Rotating frame", "Inertial frame"])
        self.frame.setToolTip("Rotating frame: both primaries are at rest, and lengths are scaled by their instantaneous distance. "
                              "Inertial frame: non-rotating axes centred on the larger primary, with the initial orbital plane of the smaller one as x–y plane.")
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
        self.group = _group("Ephemeris model", [about, ("Epoch", self.date), ("Periods", self.revs), *more, self.go, self.info_text])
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
                s.line(ideal, IDEAL, 3.0)
                for n, q in m.lagrange_points().items():
                    if np.linalg.norm(q - box.mean(0)) < 1.6 * ext:
                        s.points(q, (255, 90, 200), 5)
                        s.label(q + [0, 0, 0.03 * ext], n, (255, 150, 220))
            else:
                s.line(at[1], colors[1], 1.2, 0.5)
            s.line(P, REAL, 2.6, 0.9)

        def info(i):
            rows = [S.mjd2000_to_date(r["t"][i])[:16].replace("T", " "), f"day {t[i]:,.1f} of {t[-1]:,.1f}"]
            pos = np.asarray(r["inertial"][i])
            for n, p, q in zip(names, m.primaries, (np.zeros(3), np.asarray(r["companion"][i]))):
                rows.append(f"{n:9s} altitude {np.linalg.norm(pos - q) - RADIUS.get(p, 0.0):13,.0f} km")
            return "\n".join(rows)
        day = t[-1] / 40.0
        self.time_bar.show()
        self.load(t, P, bodies, static=static, extent=ext, info=info, grid=False, fmt_time=lambda q: f"day {q:,.1f}",
                  speeds=(("Slow", day / 2), ("Normal", day), ("Fast", 3 * day)), speed_index=1, trail_color=REAL, trail_width=4.0,
                  trail=t[-1] / r["revs"] * 0.5, fit=box)
        self.scene.set_legend(([(IDEAL, "CR3BP")] if turning else [(colors[1], f"orbit of the {names[1]}")])
                              + [(REAL, "ephemeris model")])
