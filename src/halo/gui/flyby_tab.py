"""Interplanetary page, tab Gravity assist: one flyby in eight steps, in 3D, with the B-plane as a target to click on."""
from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl
from PySide6 import QtCore, QtWidgets

from .. import constants as C
from .. import flyby_steps as F
from .common import _button, _spin, col
from .flyby_text import NAME, STEPS, step_html
from .theme import current_theme
from .views import Scene3D, pen, plot2d

IN, OUT, PLANET, AIM, BAD, SLATE = (90, 170, 255), (255, 190, 80), (110, 225, 160), (255, 235, 100), (255, 105, 105), (148, 163, 184)
AXIS = {"S": (150, 205, 255), "T": (95, 235, 155), "R": (255, 130, 175)}


class GravityAssistTab(QtWidgets.QWidget):
    def __init__(self, page):
        super().__init__(page)
        self.page, self._b, self._own, self._shown, self._scene_of = page, None, None, None, None
        self.flyby = QtWidgets.QComboBox()
        for k, f in F.flown().items():
            self.flyby.addItem(f["name"], k)
        self.altitude = _spin(1000.0, 10.0, 5e6, 100.0, 0, "km")
        self.angle = _spin(0.0, 0.0, 360.0, 5.0, 1, "°")
        self.angle.setWrapping(True)
        self.angle.setToolTip("Direction of B in the B-plane, from T towards R")
        self.reset = _button("As flown")
        self.play = _button("▶ Play")
        self.play.setCheckable(True)
        self.play.setToolTip("Animation of the motion on the planetocentric hyperbola, accelerated in time")
        top = QtWidgets.QHBoxLayout()
        top.setContentsMargins(6, 4, 6, 0)
        for w in (QtWidgets.QLabel("Flyby"), self.flyby, QtWidgets.QLabel("Altitude"), self.altitude, QtWidgets.QLabel("Angle θ of B"), self.angle, self.reset, self.play):
            top.addWidget(w)
        top.addStretch(1)
        self.scene, self.text = Scene3D(), page.live_text(self, lesson=True, diagram="flyby")
        self.plot = plot2d("", "", "")
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        steps = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(steps)
        h.setContentsMargins(6, 4, 6, 0)
        h.setSpacing(4)
        self.buttons, self.label = QtWidgets.QButtonGroup(self), QtWidgets.QLabel()
        for k, name in enumerate(STEPS):
            b = QtWidgets.QToolButton()
            b.setText(str(k + 1))
            b.setObjectName("step")
            b.setCheckable(True)
            b.setToolTip(name)
            b.setMinimumSize(30, 26)
            self.buttons.addButton(b, k)
            h.addWidget(b)
        self.buttons.button(0).setChecked(True)
        self.back, self.next = _button("‹ Back"), _button("Next ›")
        h.addWidget(self.back)
        h.addWidget(self.next)
        h.addWidget(self.label, 1)
        up = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(up)
        v.setContentsMargins(0, 0, 0, 4)
        v.addWidget(steps)
        v.addWidget(self.scene, 1)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(up)
        left.addWidget(self.plot)
        left.setSizes([480, 290])
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(left, 1)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._tick)
        self.play.toggled.connect(self._play)
        self.buttons.idClicked.connect(self.draw)
        self.back.clicked.connect(lambda: self.go(self.step() - 1))
        self.next.clicked.connect(lambda: self.go(self.step() + 1))
        self.flyby.currentIndexChanged.connect(self.as_flown)
        self.reset.clicked.connect(self.as_flown)
        for w in (self.altitude, self.angle):
            w.valueChanged.connect(self.compute)

    # ---- the flyby
    def case(self):
        """The data of the flyby that is chosen."""
        k = self.flyby.currentData()
        return self._own if k == "own" else F.flown().get(k)

    def as_flown(self, *_):
        c = self.case()
        if c is None:
            return
        for w, x in ((self.altitude, c["altitude"]), (self.angle, c["theta_deg"] % 360)):
            w.blockSignals(True)
            w.setValue(x)
            w.blockSignals(False)
        self.reset.setText("As designed" if self.flyby.currentData() == "own" else "As flown")
        self._scene_of = None
        self.compute()

    def show_node(self, n):
        """A flyby of the user's own mission (a node of a solution of this page)."""
        BT, BR = n["bplane"]["BT"], n["bplane"]["BR"]
        self._own = dict(name=f"Your mission: {NAME.get(n['body'].upper(), n['body'].title())}, {n['date']}", planet=n["body"].upper(), r_planet=n["r_planet"],
                         v_planet=n["v_planet"], vinf_in=n["v_in_rel"], altitude=n["altitude"], theta_deg=float(np.degrees(np.arctan2(BR, BT))) % 360)
        i = self.flyby.findData("own")
        self.flyby.blockSignals(True)
        if i < 0:
            self.flyby.insertItem(0, "", "own")
            i = 0
        self.flyby.setItemText(i, self._own["name"])
        self.flyby.setCurrentIndex(i)
        self.flyby.blockSignals(False)
        self.as_flown()

    def flown_here(self):
        """True while altitude and angle are those of the real flyby."""
        c = self.case()
        return abs(self.altitude.value() - c["altitude"]) < 1.0 and abs((self.angle.value() - c["theta_deg"] + 180) % 360 - 180) < 0.11

    def compute(self, *_):
        c = self.case()
        if c is None:
            self.text.set_math("<p>There are no flybys to show.</p>")
            return
        same = self.flown_here()
        h, th = (c["altitude"], c["theta_deg"]) if same else (self.altitude.value(), self.angle.value())
        self._b = F.build(c["planet"], c["r_planet"], c["v_planet"], c["vinf_in"], h, np.radians(th))
        if same and "real" in c:
            self._b["real"] = c["real"]
        self._shown = None
        if self.isVisible():
            self.draw()

    def showEvent(self, e):
        super().showEvent(e)
        if self._b is None:
            self.as_flown()
        elif self._shown is None:
            self.draw()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.play.setChecked(False)

    def theme_changed(self):
        self._shown = None
        if self._b is not None and self.isVisible():
            self.draw()

    def step(self):
        return self.buttons.checkedId()

    def go(self, k):
        self.buttons.button(int(np.clip(k, 0, len(STEPS) - 1))).setChecked(True)
        self.draw()

    # ---- the spacecraft on the move
    def _play(self, on):
        self.play.setText("❚❚ Stop" if on else "▶ Play")
        if on:
            if self.step() not in range(1, 6):
                self.go(1)
            self._time = 0.0
            self._timer.start()
        else:
            self._timer.stop()

    def _tick(self):
        t = self._path[0]
        self._time = (self._time + 0.03 / 9.0) % 1.0
        self._place(float(np.interp(self._time, (0, 1), (t[0], t[-1]))))

    def _place(self, now):
        t, r, v = self._path
        p = np.array([np.interp(now, t, r[:, j]) for j in range(3)])
        self._craft.setData(pos=p[None, :] / self._b["R"])
        self.scene.set_hud(f"{'-' if now < 0 else '+'}{abs(now) / 3600:.1f} h from the closest point\n{np.linalg.norm(p) - self._b['R']:,.0f} km above {NAME[self._b['planet']]}"
                           f"\n{np.interp(now, t, v):.2f} km/s")

    # ---- drawing
    def draw(self, *_):
        b, k = self._b, self.step()
        if b is None:
            return
        self.label.setText(STEPS[k])
        self.back.setEnabled(k > 0)
        self.next.setEnabled(k < len(STEPS) - 1)
        self.play.setEnabled(1 <= k <= 5)
        if not 1 <= k <= 5:
            self.play.setChecked(False)
        kind = "sun" if k in (0, 6, 7) else "planet"
        kind += "" if k in (0, 6, 7) else " path" if k <= 2 else " aim"
        keep = dict(self.scene.opts) if self._scene_of == (kind, b["planet"], self.flyby.currentData()) else None
        (self._draw_sun if kind == "sun" else self._draw_planet)(b, k)
        if keep:
            self.scene.opts["center"] = keep["center"]
            self.scene.setCameraPosition(distance=keep["distance"], elevation=keep["elevation"], azimuth=keep["azimuth"])
        self._scene_of = (kind, b["planet"], self.flyby.currentData())
        self._draw_plot(b, k)
        key = (k, current_theme(), b["altitude"], b["theta"], self.flyby.currentData())
        if key != self._shown:
            self._shown = key
            self.text.set_math(lambda: step_html(b, k, current_theme()))

    def _arrow(self, a, d, color, name="", width=2.6):
        """An arrow from a to a + d."""
        s, a, d = self.scene, np.asarray(a, float), np.asarray(d, float)
        n = np.linalg.norm(d)
        s.line(np.vstack([a, a + d]), color, width)
        side = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 * n else [1.0, 0.0, 0.0])
        side /= max(np.linalg.norm(side), 1e-12)
        up = np.cross(d / n, side)
        tip = a + d
        s.lines([np.vstack([tip, tip - 0.10 * d + 0.04 * n * q]) for q in (side, -side, up, -up)], color, width, 1.0)
        if name:
            s.label(a + 1.07 * d, name, tuple(min(255, c + 30) for c in color), 12)

    def _draw_sun(self, b, k):
        s, au, r = self.scene, C.AU, b["r_planet"]
        far = 2.2 * np.linalg.norm(r)
        s.begin(np.linalg.norm(r) / au * 1.4, grid=False)
        s.body("sun", (0, 0, 0), 0.05 * np.linalg.norm(r) / au, (255, 214, 96))
        name, view, at = NAME[b["planet"]].replace("the ", ""), [], r / au

        def orbit(v, color, w, alpha=1.0):
            X = F.orbit_points(r, v, r_max=far) / au
            s.line(X, color, w, alpha)
            return X
        view.append(orbit(b["v_planet"], PLANET, 1.6, 0.6))
        X = orbit(b["V_in"], IN, 2.4, 1.0 if k == 0 else 0.7)
        view.append(X[np.linalg.norm(X, axis=1) < far / au])
        legend = [(PLANET, f"Orbit of {NAME[b['planet']]}"), (IN, "Orbit before the flyby")]
        s.points(at, PLANET, 10)
        s.label(at + [0, 0, 0.05 * np.linalg.norm(at)], name)
        L = 0.45 * np.linalg.norm(at) / max(np.linalg.norm(q) for q in (b["V_in"], b["V_out"], b["v_planet"]))
        if k == 0:
            self._arrow(at, b["v_planet"] * L, PLANET, "V planet")
            self._arrow(at, b["V_in"] * L, IN, "V in")
            self._arrow(at + b["v_planet"] * L, b["vinf_in"] * L, AIM, "v∞ in")
            legend.append((AIM, "Velocity relative to the planet"))
        else:
            Y = orbit(b["V_out"], OUT, 2.6)
            view.append(Y[np.linalg.norm(Y, axis=1) < far / au])
            legend.append((OUT, "Orbit after the flyby"))
            if k == 6:
                self._arrow(at, b["V_in"] * L, IN, "V in")
                self._arrow(at, b["V_out"] * L, OUT, "V out")
        view.append(at[None, :] + np.array([b["v_planet"], b["V_in"], b["V_out"]]) * L)
        s.set_legend(legend)
        s.fit(np.vstack(view))

    def _disc(self, S, T, Rh, r0, r1, color, alpha):
        """A translucent ring in the B-plane."""
        th = np.linspace(0, 2 * np.pi, 97)
        e = np.cos(th)[:, None] * T + np.sin(th)[:, None] * Rh
        V = np.vstack([r0 * e, r1 * e]).astype(np.float32)
        n = len(th)
        f = np.array([[i, i + 1, n + i] for i in range(n - 1)] + [[i + 1, n + i + 1, n + i] for i in range(n - 1)], np.uint32)
        it = gl.GLMeshItem(vertexes=V, faces=f, color=(*(c / 255 for c in color), alpha), smooth=False, shader=None, glOptions="translucent")
        it.setDepthValue(10)
        self.scene.addItem(it)
        return e

    def _draw_planet(self, b, k):
        s, R = self.scene, b["R"]
        reach = max(9.0 * R, 2.6 * b["b"])
        self._path = F.path(b["vinf_in"], b["rp"], b["theta"], b["mu"], reach)
        P, S, B = self._path[1] / R, b["S"], b["B"] / R
        L = reach / R
        s.begin(L, grid=False, sun_dir=tuple(-b["r_planet"] / np.linalg.norm(b["r_planet"])))
        s.body(b["planet"], (0, 0, 0), 1.0, col(b["planet"]))
        half = len(P) // 2
        s.line(P[: half + 1], IN, 3.0)
        s.line(P[half:], OUT, 3.0)
        legend = [(IN, "Approach"), (OUT, "Departure")]
        close = P[half]
        if k in (1, 2):
            s.points(close, (255, 255, 255), 9)
            s.label(1.12 * close, f"closest point, {b['altitude']:,.0f} km", (240, 244, 250), 11)
        # asymptotes
        So = b["vinf_out"] / b["vinf"]
        Bo = (np.sin(b["turn"]) * S + np.cos(b["turn"]) * b["Bh"]) * b["b"] / R      # same distance from the planet on the way out
        s.line(np.vstack([B - L * S, B + 0.45 * L * S]), IN, 1.4, 0.55)
        if k in (1, 2, 5):
            s.line(np.vstack([Bo - 0.45 * L * So, Bo + L * So]), OUT, 1.4, 0.55)
        if k == 1:
            self._arrow(B - 0.98 * L * S, 0.22 * L * S, IN, "v∞ in")
            self._arrow(Bo + 0.7 * L * So, 0.22 * L * So, OUT, "v∞ out")
        if k == 2:                                                 # the two directions at one point
            c = 0.62 * L
            self._arrow((0, 0, 0), c * S, IN, "in")
            self._arrow((0, 0, 0), c * So, OUT, "out")
            f = np.linspace(0, b["turn"], 40)[:, None]
            s.line(0.45 * L * (np.cos(f) * S - np.sin(f) * b["Bh"]), AIM, 2.4)
            m = b["turn"] / 2
            s.label(0.5 * L * (np.cos(m) * S - np.sin(m) * b["Bh"]), f"δ = {np.degrees(b['turn']):.1f}°", AIM, 13)
            legend.append((AIM, "Turn angle δ"))
        if k in (3, 4, 5):
            size = max(1.35 * b["b"], 1.5 * b["b_impact"]) / R
            e = self._disc(S, b["T"], b["Rh"], 0.0, size, (95, 150, 235), 0.16)
            s.line(size * e, (95, 150, 235), 1.4, 0.8)
            legend.append(((95, 150, 235), "B-plane"))
            if k == 3:
                for n in ("S", "T", "R"):
                    self._arrow((0, 0, 0), 1.05 * size * {"S": S, "T": b["T"], "R": b["Rh"]}[n], AXIS[n], n)
            else:
                s.line(b["b_impact"] / R * e, BAD, 2.0, 0.9)
                legend.append((BAD, "Impact radius"))
            if k == 4:
                self._disc(S, b["T"], b["Rh"], 1.0, b["b_impact"] / R, BAD, 0.16)
                s.line(b["b_min"] / R * e, OUT, 1.4, 0.7)
            s.line(np.vstack([np.zeros(3), B]), AIM, 3.4)
            s.points(B, AIM, 11)
            s.label(1.1 * B, "B", AIM, 14)
        if k == 5:
            fan = [F.path(b["vinf_in"], b["rp"], th, b["mu"], reach, 121)[1] / R for th in np.radians(np.arange(0, 360, 15))]
            s.lines([q[60:] for q in fan], (200, 170, 120), 1.0, 0.35)
            legend.append(((200, 170, 120), "Other directions of B"))
            self._arrow(1.6 * close, 0.35 * L * b["v_planet"] / np.linalg.norm(b["v_planet"]), PLANET, "motion of the planet")
        self._craft = s.points(P[0], (255, 255, 255), 9)
        s.set_legend(legend)
        # look at the plane of the flyby from above; at the B-plane from the side on which the spacecraft comes in
        h = np.cross(B, S) / np.linalg.norm(B)
        look = h * (1.0 if h[2] >= 0 else -1.0) + 0.35 * b["Bh"] - 0.25 * S if k <= 2 else -0.8 * S + 0.55 * b["T"] * (1 if b["T"] @ b["Bh"] < 0 else -1) - 0.35 * b["Rh"]
        look /= np.linalg.norm(look)
        s.setCameraPosition(elevation=float(np.degrees(np.arcsin(look[2]))), azimuth=float(np.degrees(np.arctan2(look[1], look[0]))))
        s.fit(np.vstack([P, B - 0.8 * L * S]))

    def _draw_plot(self, b, k):
        p = self.plot
        p.clear()
        p.addLegend(offset=(-10, 10))
        it = p.getPlotItem()
        it.setLogMode(x=False, y=False)
        p.setAspectLocked(k in (0, 3, 4, 6))
        name = NAME[b["planet"]]
        now = dict(pen=None, symbol="o", symbolSize=11, symbolBrush=AIM, name="This flyby")

        def names(title, x, y):
            it.setTitle(title)
            it.setLabel("bottom", x)
            it.setLabel("left", y)

        def level(y, color, text, style="dash"):
            x = p.getViewBox().viewRange()[0]
            p.addLine(y=y, pen=pen(color, 1.4, style), label=text, labelOpts=dict(position=0.08, color=color, anchors=[(0, 1), (0, 1)])) if x else None
        if k in (0, 6):
            names("The velocities from above, seen from the Sun", "Vx [km/s]", "Vy [km/s]")
            for v, c, n in ((b["v_planet"], PLANET, f"Velocity of {name}"), (b["V_in"], IN, "Before"), *(((b["V_out"], OUT, "After"),) if k else ())):
                p.plot([0, v[0]], [0, v[1]], pen=pen(c, 2.6), name=n)
                p.plot([v[0]], [v[1]], pen=None, symbol="o", symbolSize=8, symbolBrush=c)
            for v, c in ((b["V_in"], IN), *(((b["V_out"], OUT),) if k else ())):
                p.plot([b["v_planet"][0], v[0]], [b["v_planet"][1], v[1]], pen=pen(AIM if k == 0 else c, 2.0, "dash"), name="v∞" if c == IN else None)
        elif k == 1:
            names(f"Speed seen from {name}", "hours from the closest point", "speed [km/s]")
            t, r, v = self._path
            p.plot(t / 3600, v, pen=pen(OUT, 2.4), name="Speed")
            level(b["vinf"], IN, "v∞")
        elif k == 2:
            names("Turn of the velocity", "log₁₀ of the altitude [km]", "δ [°]")
            h = np.geomspace(100.0 if b["R"] < 3e4 else 3000.0, max(60 * b["R"], 4 * b["altitude"]), 200)
            p.plot(np.log10(h), np.degrees(F.hyperbola(b["vinf"], b["R"] + h, b["mu"])["turn"]), pen=pen(IN, 2.4), name=f"v∞ = {b['vinf']:.1f} km/s")
            p.plot([np.log10(b["altitude"])], [np.degrees(b["turn"])], **now)
        elif k in (3, 4):
            names("The B-plane. Click to aim", "B·T [1000 km]", "B·R [1000 km]")
            it.invertY(True)                                       # R points down, as in navigation
            th = np.linspace(0, 2 * np.pi, 200)

            def circle(r, c, w=1.8, style=None, n=None):
                p.plot(r * np.cos(th) / 1e3, r * np.sin(th) / 1e3, pen=pen(c, w, style) if style else pen(c, w), name=n)
            circle(b["R"], col(b["planet"]), 2.4, n=name[0].upper() + name[1:])
            circle(b["b_impact"], BAD, 2.0, n="Impact")
            if k == 4:
                circle(b["b_min"], OUT, 1.6, "dash", n=f"{b['r_min'] - b['R']:,.0f} km altitude")
            B = np.array([b["B"] @ b["T"], b["B"] @ b["Rh"]]) / 1e3
            p.plot([0, B[0]], [0, B[1]], pen=pen(AIM, 2.6))
            p.plot([B[0]], [B[1]], **{**now, "name": "B"})
        elif k == 5:
            names("Change of the energy about the Sun", "θ [°]", "ΔE [km²/s²]")
            d = np.degrees(b["thetas"])
            p.plot(d, b["sweep"]["E"] - b["before"]["E"], pen=pen(OUT, 2.4), name="At this altitude")
            p.plot([np.degrees(b["theta"]) % 360], [b["dE"]], **now)
            level(0.0, SLATE, "")
        else:
            names("Period of the new orbit. Click on a resonance", "θ [°]", f"period / period of {name}")
            d, y = np.degrees(b["thetas"]), b["sweep"]["period"] / b["own"]["period"]
            ok = np.isfinite(y) & (y < 12)
            p.plot(d[ok], y[ok], pen=pen(OUT, 2.4), name="At this altitude", connect="finite")
            for m, n in {q[:2] for q in b["resonances"]}:
                level(m / n, SLATE, f"{m}:{n}")
            if b["resonances"]:
                p.plot([np.degrees(q[2]) for q in b["resonances"]], [q[0] / q[1] for q in b["resonances"]], pen=None, symbol="d", symbolSize=11, symbolBrush=PLANET,
                       name="Resonances")
            y0 = b["after"]["period"] / b["own"]["period"]
            if y0 < 12:
                p.plot([np.degrees(b["theta"]) % 360], [y0], **now)
        if k not in (3, 4):
            it.invertY(False)
        p.autoRange()

    # ---- clicks in the plot
    def _clicked(self, e):
        b, k = self._b, self.step()
        box = self.plot.getPlotItem().vb
        if b is None or k not in (3, 4, 5, 7) or not box.sceneBoundingRect().contains(e.scenePos()):
            return
        q = box.mapSceneToView(e.scenePos())
        self.aim(q.x(), q.y())

    def aim(self, x, y):
        """Take the flyby at a point of the plot of this step: a point of the B-plane, or the direction θ."""
        b, k = self._b, self.step()
        if k in (3, 4):
            r = np.hypot(x, y) * 1e3
            if r <= b["b_impact"]:
                self.page.note("Inside this circle the spacecraft hits the planet", "warn")
                return
            h, th = float(F.rp_of_b(r, b["vinf"], b["mu"])) - b["R"], np.degrees(np.arctan2(y, x)) % 360
        else:
            h, th = b["altitude"], float(x) % 360
            near = [q for q in b["resonances"] if abs(np.degrees(q[2]) - th) < 8 and abs(q[0] / q[1] - y) < 0.25] if k == 7 else []
            if near:
                th = float(np.degrees(min(near, key=lambda q: abs(np.degrees(q[2]) - th))[2]))
        for w, v in ((self.altitude, h), (self.angle, th)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.page.note("")
        self.compute()


