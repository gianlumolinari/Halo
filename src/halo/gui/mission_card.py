"""The mission on one page: target, dates, Δv, rocket and pictures.

Filled from `win.mission["card"]` (the trajectory selected on the
Interplanetary page) and the rockets page. Saves the page as PNG or PDF and the
trajectory as CCSDS OEM or SPICE SPK.
"""
from __future__ import annotations

import html
import math
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .common import _button
from .theme import tokens

W, H = 1120, 540


def picture(scene, labels=False):
    """What a 3D view shows, with or without its labels and legend."""
    try:
        if not labels:
            return QtGui.QPixmap.fromImage(scene.grabFramebuffer())
        scene.set_view_bar_visible(False)
        try:
            return scene.grab()
        finally:
            scene.set_view_bar_visible(True)
    except Exception:  # noqa: BLE001 (no OpenGL: offscreen tests)
        return QtGui.QPixmap()


def fitted(pm, w, h, crop):
    """The picture in a label of w x h points: cropped to fill it, or whole."""
    lab = QtWidgets.QLabel()
    lab.setFixedSize(w, h)
    lab.setAlignment(QtCore.Qt.AlignCenter)
    if pm is not None and not pm.isNull():
        r = 2.0                                                       # pixels per point: sharp on screen and in the PDF
        s = pm.scaled(int(r * w), int(r * h), QtCore.Qt.KeepAspectRatioByExpanding if crop else QtCore.Qt.KeepAspectRatio,
                      QtCore.Qt.SmoothTransformation)
        if crop:
            s = s.copy((s.width() - int(r * w)) // 2, (s.height() - int(r * h)) // 2, int(r * w), int(r * h))
        s.setDevicePixelRatio(r)
        lab.setPixmap(s)
    return lab


class MissionCard(QtWidgets.QDialog):
    def __init__(self, win, rockets):
        super().__init__(win)
        self.win, self.rockets = win, rockets
        self.setWindowTitle("Mission card")
        self.page = QtWidgets.QWidget()
        self.page.setFixedSize(W, H)
        self.page.setObjectName("card")
        g = QtWidgets.QGridLayout(self.page)
        g.setContentsMargins(26, 20, 26, 16)
        g.setHorizontalSpacing(14)
        c = rockets.card or {}
        title = QtWidgets.QLabel(f"Mission to {'the Moon' if self.moon() else c['target']}" if c else "Launch")
        title.setObjectName("h1")
        g.addWidget(title, 0, 0, 1, 3)
        self.text = QtWidgets.QLabel(self.table_html())
        self.text.setAlignment(QtCore.Qt.AlignTop)
        self.text.setWordWrap(True)
        g.addWidget(self.text, 1, 0)
        g.addWidget(fitted(win.mission.get("pictures", {}).get("trajectory") if c else None, 520, 400, False), 1, 1)
        g.addWidget(fitted(picture(rockets.scene3d), 150, 400, True), 1, 2)
        from .. import __version__
        foot = QtWidgets.QLabel(f"Halo {__version__}. Preliminary design: {c.get('model', 'Launch energy only')}.")
        foot.setObjectName("hint")
        g.addWidget(foot, 2, 0, 1, 3)
        g.setRowStretch(1, 1)
        g.setColumnStretch(0, 1)

        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(self.page)
        row = QtWidgets.QHBoxLayout()
        for text, fn, on in (("Save as PDF…", lambda: self.save("pdf"), True), ("Save as PNG…", lambda: self.save("png"), True),
                             ("Trajectory as OEM…", lambda: self.trajectory("oem"), self.can_export()),
                             ("Trajectory as SPK…", lambda: self.trajectory("spk"), self.can_export())):
            b = _button(text)
            b.setEnabled(on)
            b.clicked.connect(lambda _=False, f=fn: f())
            row.addWidget(b)
        row.addStretch(1)
        close = _button("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        v.addLayout(row)

    def rows(self):
        c, p, r = self.rockets.card or {}, self.rockets, self.rockets.selected_row()
        out = []
        if c:
            out += [("Route", c["route"]), ("Launch", c["launch"]), ("Arrival", c["arrival"]),
                    ("Time of flight", f"{c['tof_days']:,.0f} days" if c["tof_days"] > 20 else f"{c['tof_days']:.2f} days"),
                    ("At arrival", c["arrival_text"])]
        out += [("Launch energy C3", f"{p.c3_sp.value():.2f} km²/s²"), ("Onboard Δv", f"{p.dv.value():.3f} km/s"),
                ("Dry mass", f"{p.dry.value():,.0f} kg"),
                ("Launch mass", f"{p.wet_mass():,.0f} kg (specific impulse {p.isp.value():.0f} s)")]
        if r:
            out.append(("Rocket", r["name"]))
            if math.isfinite(r["capacity_kg"]):
                out += [("Its payload at this C3", f"{r['capacity_kg']:,.0f} kg"),
                        ("Margin", f"{r['margin_kg']:+,.0f} kg ({r['margin_pct']:+.0f} %)")]
            else:
                out.append(("Its payload at this C3", r["why"]))
        return out

    def table_html(self):
        return "<table cellpadding=5>" + "".join(
            f"<tr><td style='color:{tokens()['text_dim']}'>{html.escape(k)}</td><td><b>{html.escape(str(v))}</b></td></tr>" for k, v in self.rows()) + "</table>"

    def can_export(self):
        m = self.win.mission
        if self.moon():
            return m.get("path", {}).get("states") is not None
        return bool(self.rockets.card and m.get("mga") and m["mga"]["solution"].get("x") is not None)

    def moon(self):
        return (self.rockets.card or {}).get("target") == "Moon"

    def save(self, kind, path=None):
        name = (self.rockets.card or {}).get("target", "launch").replace(" ", "_")
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the card", str(Path.home() / f"mission_{name}.{kind}"),
                                                            f"{kind.upper()} (*.{kind})")
        if not path:
            return None
        pm = QtGui.QPixmap(2 * W, 2 * H)
        pm.setDevicePixelRatio(2.0)
        pm.fill(QtGui.QColor(16, 20, 30))
        self.page.render(pm)
        if kind == "png":
            pm.save(path)
        else:
            w = QtGui.QPdfWriter(path)
            w.setPageSize(QtGui.QPageSize(QtCore.QSizeF(W * 0.28, H * 0.28), QtGui.QPageSize.Millimeter))
            w.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0))
            q = QtGui.QPainter(w)
            q.drawPixmap(QtCore.QRect(0, 0, w.width(), w.height()), pm)
            q.end()
        self.win.log(f"mission card saved: {path}")
        return path

    def trajectory(self, fmt, path=None):
        m, done = self.win.mission, lambda p: self.win.log(f"trajectory saved: {p}")
        if not path:
            ext = {"oem": "oem", "spk": "bsp"}[fmt]
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the trajectory", str(Path.home() / f"trajectory.{ext}"), f"*.{ext}")
        if path:
            if self.moon():
                self.win.run("export_path", done, path=path, fmt=fmt, **m["path"])
            else:
                self.win.run("export_mga", done, spec=m["mga"]["spec"], bodies=self.win.bodies, x=m["mga"]["solution"]["x"], path=path,
                             fmt=fmt)
        return path
