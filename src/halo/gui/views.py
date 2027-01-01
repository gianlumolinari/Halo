"""Plot widgets: an OpenGL 3D scene and 2D plots (pyqtgraph)."""
from __future__ import annotations

import math
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from OpenGL import GL
from PySide6 import QtCore, QtGui, QtWidgets

from .stage import TimeBar

pg.setConfigOptions(antialias=True, background=(14, 17, 23), foreground=(200, 205, 215))


def rgba(c, a=1.0):
    c = QtGui.QColor(*c) if isinstance(c, tuple) else QtGui.QColor(c)
    return (c.redF(), c.greenF(), c.blueF(), a)


_glass = None
LEVELS = 0.1        # height between the lines on a translucent surface, in units of the scene


def _glass_shader():
    """Light from the upper left of the eye on both sides, a dense rim where the surface is seen edge on, and thin lines
    of equal height."""
    global _glass
    if _glass is None:
        from pyqtgraph.opengl import shaders as sh
        _glass = sh.ShaderProgram(None, [sh.VertexShader("""
                uniform mat4 u_mvp;
                uniform mat3 u_normal;
                attribute vec4 a_position;
                attribute vec3 a_normal;
                attribute vec4 a_color;
                varying vec4 v_color;
                varying vec3 v_normal;
                varying float v_height;
                void main() {
                    v_normal = u_normal * a_normal;
                    v_color = a_color;
                    v_height = a_position.z;
                    gl_Position = u_mvp * a_position;
                }
            """), sh.FragmentShader("""
                #ifdef GL_ES
                #extension GL_OES_standard_derivatives : enable
                precision mediump float;
                #endif
                varying vec4 v_color;
                varying vec3 v_normal;
                varying float v_height;
                void main() {
                    vec3 n = normalize(v_normal);
                    n *= sign(n.z + 1e-6);
                    vec3 light = normalize(vec3(-0.5, 0.75, 0.6));
                    float lit = max(dot(n, light), 0.0);
                    float rim = pow(1.0 - n.z, 2.5);
                    float h = v_height / LEVELS;
                    float line = (1.0 - smoothstep(0.6, 1.6, abs(fract(h + 0.5) - 0.5) / max(fwidth(h), 1e-6)))
                                 * (1.0 - smoothstep(0.15, 0.4, fwidth(h))) * step(1e-5, fwidth(h));
                    vec3 rgb = v_color.rgb * (0.22 + 1.05 * lit) + vec3(0.55, 0.75, 1.0) * (0.55 * rim + 0.35 * line);
                    float a = v_color.a * (0.55 + 0.75 * lit) + 0.5 * rim + 0.13 * line;
                    gl_FragColor = vec4(clamp(rgb, 0.0, 1.0) * clamp(a, 0.0, 0.9), 1.0);
                }
            """.replace("LEVELS", f"{LEVELS:.4f}"))])
    return _glass


def spread(centres, sizes, gap=2.0):
    """Top left corners of labels with these centres and sizes [px]; a label that would cover one before it moves up or down, by as little as possible."""
    done = []
    for (x, y), (w, h) in zip(centres, sizes):
        a, b = round(x - w / 2), round(y - h / 2)
        near = [q for q in done if q[0] < a + w and a < q[0] + q[2]]

        def free(c):
            return all(c + h + gap <= q[1] or q[1] + q[3] + gap <= c for q in near)
        if not free(b):
            tries = [q[1] - h - gap for q in near] + [q[1] + q[3] + gap for q in near]
            b = min((c for c in tries if free(c)), key=lambda c: abs(c - b), default=b)
        done.append((a, b, w, h))
    return [(q[0], q[1]) for q in done]


class _LabelOverlay(QtWidgets.QWidget):
    """Pure CPU-rasterized HiDPI label overlay on top of Scene3D.

    Each label pill is rasterized into an LRU-cached 32-bit ARGB32_Premultiplied
    ``QImage`` using Qt's CPU raster paint engine (``QRasterPaintEngine`` + CoreText)
    and blitted via ``drawImage``. This completely bypasses ``QOpenGL2PaintEngineEx``'s
    1-byte alpha glyph atlas (which suffers from diagonal-stripe ``GL_UNPACK_ALIGNMENT``
    corruption on Apple Silicon OpenGL child widgets) and renders razor-sharp Retina
    text on macOS, Windows, and Linux.
    """

    _MAX_CACHE = 512

    def __init__(self, parent: QtWidgets.QWidget):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._labels: list[tuple[float, float, str, QtGui.QColor, QtGui.QFont]] = []
        self._cache: dict[tuple, QtGui.QImage] = {}

    def set_labels(self, labels: list[tuple[float, float, str, QtGui.QColor, QtGui.QFont]]):
        self._labels = list(labels)
        self.update()

    def _render_pill(self, text: str, color: QtGui.QColor, font: QtGui.QFont, dpr: float) -> QtGui.QImage:
        key = (text, color.rgba(), font.family(), font.pointSize(), int(font.weight()), round(dpr, 2))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        fm = QtGui.QFontMetricsF(font)
        lines = text.splitlines() or [text]
        tw = max(fm.horizontalAdvance(ln) for ln in lines)
        th = fm.height() * len(lines)
        pad_x, pad_y = 8.0, 3.5
        rw = math.ceil(tw + 2.0 * pad_x)
        rh = math.ceil(th + 2.0 * pad_y)
        pw = max(4, int(math.ceil(rw * dpr)))
        ph = max(4, int(math.ceil(rh * dpr)))
        img = QtGui.QImage(pw, ph, QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        img.fill(QtCore.Qt.GlobalColor.transparent)
        p = QtGui.QPainter(img)
        try:
            p.setRenderHints(
                QtGui.QPainter.RenderHint.Antialiasing
                | QtGui.QPainter.RenderHint.TextAntialiasing
            )
            rect = QtCore.QRectF(0.75, 0.75, rw - 1.5, rh - 1.5)
            p.setFont(font)
            p.setPen(QtGui.QColor(4, 7, 13, 150))                      # a dark edge keeps the text readable over a bright line
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                p.drawText(rect.translated(dx, dy), QtCore.Qt.AlignmentFlag.AlignCenter, text)
            p.setPen(color)
            p.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, text)
        finally:
            p.end()
        if len(self._cache) >= self._MAX_CACHE:
            self._cache.clear()
        self._cache[key] = img
        return img

    def paintEvent(self, _e):
        if not self._labels:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            images = [self._render_pill(text, color, font, dpr) for _x, _y, text, color, font in self._labels]
            sizes = [(i.width() / dpr, i.height() / dpr) for i in images]
            for img, (rx, ry) in zip(images, spread([(q[0], q[1]) for q in self._labels], sizes)):
                painter.drawImage(QtCore.QPointF(rx, ry), img)
        finally:
            painter.end()


class GLCrispLabelItem(gl.GLTextItem):
    """Projects a 3D anchor point to 2D screen space and delegates drawing to
    Scene3D._label_overlay (native CoreText Retina rendering, zero GL glyph bugs)."""

    def __init__(self, pos=(0, 0, 0), text="", color=(235, 240, 248), font_size: int = 12, **kw):
        f = QtGui.QFont("Helvetica Neue", font_size, QtGui.QFont.Weight.DemiBold)
        f.setStyleStrategy(QtGui.QFont.StyleStrategy.PreferAntialias)
        col = color if isinstance(color, QtGui.QColor) else QtGui.QColor(*color[:3])
        super().__init__(pos=pos, text=text, color=col, font=f, **kw)
        self.setDepthValue(1000.0)

    def paint(self):
        if not self.text or self.view() is None:
            return
        v = self.view()
        mvp = self.mvpMatrix()
        pos = QtGui.QVector4D(float(self.pos[0]), float(self.pos[1]), float(self.pos[2]), 1.0)
        ndc = mvp.map(pos)
        if ndc.w() <= 1e-6:
            return
        nx, ny, nz = ndc.x() / ndc.w(), ndc.y() / ndc.w(), ndc.z() / ndc.w()
        if nz < -1.0 or nz > 1.0 or abs(nx) > 1.15 or abs(ny) > 1.15:
            return
        x = (nx * 0.5 + 0.5) * v.width()
        y = (0.5 - ny * 0.5) * v.height()
        if hasattr(v, "_pending_labels"):
            v._pending_labels.append((x, y, self.text, self.color, self.font))


class Scene3D(gl.GLViewWidget):
    """3D view with helpers; coordinates are in display units (AU, LU, ...).
    begin() clears the scene (GLViewWidget.reset() is the camera reset)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackgroundColor((5, 8, 15))
        self.setMinimumSize(300, 300)
        self.opts["fov"] = 48
        self.insets = [0, 0, 0, 0]             # left, top, right, bottom [px]: covered by cards; the scene is centred in the rest
        self.extent = 1.0
        self.sun_dir = (0.76, 0.48, 0.32)
        self._starfield = None
        self._pending_labels: list = []
        self._label_overlay = _LabelOverlay(self)
        self._label_overlay.setGeometry(self.rect())
        self._label_overlay.show()
        self._legend = QtWidgets.QLabel(self)
        self._legend.setStyleSheet(
            "background: rgba(11,16,28,205); color: #e2e8f4; padding: 7px 11px; "
            "border: 1px solid rgba(94,148,220,70); border-radius: 7px; font-size: 12px;"
        )
        self._legend.move(12, 12)
        self._legend.hide()
        self._hud = QtWidgets.QLabel(self)
        self._hud.setStyleSheet(
            "background: rgba(9,14,24,205); color: #dce8fb; padding: 6px 10px; "
            "border: 1px solid rgba(94,148,220,75); border-radius: 6px; "
            "font-family: Menlo, Consolas, monospace; font-size: 11px;"
        )
        self._hud.hide()
        self._earth_mode = 1  # 1=Day, 2=Night
        self._earth_items = []
        self._earth_btn = QtWidgets.QPushButton("Earth: Day", self)
        self._earth_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self._earth_btn.setToolTip("Switch Earth illumination between Day and Night")
        self._earth_btn.setStyleSheet(
            "QPushButton { background: rgba(11,18,32,210); color: #cde2ff; border: 1px solid rgba(94,148,220,115); "
            "border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: rgba(36,68,118,225); color: #ffffff; border-color: #6cc9ff; }"
        )
        self._earth_btn.clicked.connect(self.cycle_earth_lighting)
        self._earth_btn.hide()
        # Compact 3D / XY / XZ / YZ Quick-View Plane Switcher + PNG Snapshot overlay
        self._active_plane = "3D"
        self._view_bar_enabled = True
        self._view_bar = QtWidgets.QFrame(self)
        self._view_bar.setStyleSheet(
            "QFrame { background: rgba(9,14,26,205); border: 1px solid rgba(94,148,220,105); border-radius: 7px; }"
            "QPushButton { background: transparent; color: #b9cde8; border: none; border-radius: 4px; "
            "padding: 2px 6px; font-size: 10px; font-weight: 600; }"
            "QPushButton:hover { background: rgba(56,105,175,160); color: #ffffff; }"
            "QPushButton[active='true'] { background: rgba(45,130,220,210); color: #ffffff; }"
        )
        vb = QtWidgets.QHBoxLayout(self._view_bar)
        vb.setContentsMargins(4, 2, 4, 2)
        vb.setSpacing(2)
        self._plane_btns: dict[str, QtWidgets.QPushButton] = {}
        for pl, tip in (
            ("3D", "Perspective 3D view"),
            ("XY", "Top-down XY plane view (+Z normal)"),
            ("XZ", "Side XZ plane view (-Y normal)"),
            ("YZ", "Edge-on YZ plane view (+X normal)"),
        ):
            btn = QtWidgets.QPushButton(pl, self._view_bar)
            btn.setCursor(QtCore.Qt.PointingHandCursor)
            btn.setToolTip(tip)
            btn.setProperty("active", pl == "3D")
            btn.clicked.connect(lambda _=False, p=pl: self.set_view_plane(p))
            vb.addWidget(btn)
            self._plane_btns[pl] = btn
        snap_btn = QtWidgets.QPushButton("PNG", self._view_bar)
        snap_btn.setCursor(QtCore.Qt.PointingHandCursor)
        snap_btn.setToolTip("Save current 3D view as PNG image")
        snap_btn.clicked.connect(self.save_snapshot)
        vb.addWidget(snap_btn)
        self._view_bar.adjustSize()
        self._view_bar.show()
        self.begin()

    def set_insets(self, left=None, top=None, right=None, bottom=None):
        new = [q if v is None else int(v) for q, v in zip(self.insets, (left, top, right, bottom))]
        if new != self.insets:
            self.insets = new
            self._refit()
            self._place_all()
            self.update()

    def free_size(self):
        le, t, r, b = self.insets
        return max(self.width() - le - r, 120), max(self.height() - t - b, 120)

    def projectionMatrix(self, region, viewport):
        P = super().projectionMatrix(region, viewport)
        le, t, r, b = self.insets
        if not (le or t or r or b):
            return P
        M = QtGui.QMatrix4x4()                                 # as if the view had the size and the place of the free part
        M.translate((le - r) / max(self.width(), 1), (b - t) / max(self.height(), 1), 0.0)
        k = self.free_size()[0] / max(self.width(), 1)
        M.scale(k, k, 1.0)
        return M * P

    def _place_all(self):
        self._place_legend()
        self._place_earth_btn()
        self._place_view_bar()
        self._place_hud()

    def _place_legend(self):
        """Top left of the free part; a line that is longer than it goes on in the next one."""
        lg, room = self._legend, max(140, self.width() - self.insets[0] - self.insets[2] - 24)
        lg.setMinimumSize(0, 0)
        lg.setMaximumSize(16777215, 16777215)
        lg.setWordWrap(False)
        lg.adjustSize()
        if lg.width() > room:
            lg.setWordWrap(True)
            lg.setFixedWidth(room)
            lg.setFixedHeight(lg.heightForWidth(room))
        lg.move(12 + self.insets[0], 12 + self.insets[1])

    def set_view_bar_visible(self, visible: bool):
        self._view_bar_enabled = bool(visible)
        self._place_view_bar()

    def set_view_plane(self, plane: str):
        """Snap camera to 3D perspective or orthographic-like XY / XZ / YZ plane
        while preserving the current target center and zoom distance."""
        pl = str(plane).upper()
        if pl == "XY":
            self.setCameraPosition(elevation=90.0, azimuth=-90.0)
        elif pl == "XZ":
            self.setCameraPosition(elevation=0.0, azimuth=-90.0)
        elif pl == "YZ":
            self.setCameraPosition(elevation=0.0, azimuth=0.0)
        else:
            pl = "3D"
            self.setCameraPosition(elevation=30.0, azimuth=-62.0)
        self._active_plane = pl
        for k, b in self._plane_btns.items():
            b.setProperty("active", k == pl)
            b.style().unpolish(b)
            b.style().polish(b)
        self.update()

    def save_snapshot(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save 3D view", "halo_3d_view.png", "PNG (*.png)")
            if not path:
                return None
        pm = self.grab()
        pm.save(str(path), "PNG")
        return path

    def _place_view_bar(self):
        vb = getattr(self, "_view_bar", None)
        if vb is None:
            return
        if not self._view_bar_enabled or self.width() < 230 or self.height() < 150:
            vb.hide()
            return
        vb.adjustSize()
        vb.move(max(10, self.width() - vb.width() - 10), max(10, self.height() - vb.height() - 10 - self.insets[3]))
        vb.show()
        vb.raise_()

    def paintGL(self, *args, **kwargs):
        self._pending_labels = []
        super().paintGL(*args, **kwargs)
        if getattr(self, "_label_overlay", None) is not None:
            self._label_overlay.set_labels(self._pending_labels)

    def set_earth_lighting(self, mode: str | int):
        if isinstance(mode, str):
            m = mode.strip().lower()
            idx = 2 if "night" in m else 1
        else:
            idx = 2 if int(mode) == 2 else 1
        self._earth_mode = idx
        self._earth_btn.setText("Earth: Night" if idx == 2 else "Earth: Day")
        self._earth_btn.adjustSize()
        self._place_earth_btn()
        for it in list(self._earth_items):
            try:
                it.set_lighting_mode(idx)
            except Exception:
                pass
        self.update()

    def cycle_earth_lighting(self):
        self.set_earth_lighting(2 if self._earth_mode != 2 else 1)

    def _place_earth_btn(self):
        if getattr(self, "_earth_btn", None) is not None and self._earth_btn.isVisible():
            self._earth_btn.adjustSize()
            self._earth_btn.move(max(12, self.width() - self._earth_btn.width() - 12), 12)
            self._earth_btn.raise_()

    def addItem(self, item):
        super().addItem(item)
        if getattr(item, "body_key", None) == "earth" and hasattr(item, "set_lighting_mode"):
            if item not in self._earth_items:
                self._earth_items.append(item)
            item.set_lighting_mode(self._earth_mode)
            # day or night only matters where the Earth is large in the view
            if getattr(self, "_earth_btn", None) is not None and float(getattr(item, "radius", 0.0)) > 0.1 * getattr(self, "extent", 1.0):
                self._earth_btn.show()
                self._place_earth_btn()

    def showEvent(self, e):
        super().showEvent(e)
        if getattr(self, "_label_overlay", None) is not None:
            self._label_overlay.setGeometry(self.rect())
        self._place_earth_btn()
        self._place_view_bar()
        self._place_hud()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._refit()
        self._place_legend()
        if getattr(self, "_label_overlay", None) is not None:
            self._label_overlay.setGeometry(self.rect())
        self._place_earth_btn()
        self._place_view_bar()
        self._place_hud()
        if getattr(self, "_legend", None) is not None and self._legend.isVisible():
            self._legend.raise_()

    def _place_hud(self):
        hud = getattr(self, "_hud", None)
        if hud is None or not hud.isVisible():
            return
        vb = getattr(self, "_view_bar", None)
        vb_w = (vb.width() + 20) if (vb is not None and vb.isVisible()) else 12
        max_w = max(140, self.width() - vb_w - 18 - self.insets[0])
        hud.setMinimumSize(0, 0)
        hud.setMaximumSize(16777215, 16777215)
        hud.setWordWrap(False)
        hud.adjustSize()
        if hud.width() > max_w:                              # a long text goes on in the next line
            hud.setWordWrap(True)
            hud.setFixedWidth(max_w)
            hud.setFixedHeight(hud.heightForWidth(max_w))
        hud.move(12 + self.insets[0], max(12, self.height() - hud.height() - 12 - self.insets[3]))
        hud.raise_()

    def set_hud(self, text: str | None):
        if not text:
            self._hud.hide()
            return
        self._hud.setMinimumSize(0, 0)
        self._hud.setMaximumSize(16777215, 16777215)
        self._hud.setText(text)
        self._hud.show()
        self._place_hud()

    def set_legend(self, items):
        """items: [(rgb, text), ...] shown top-left over the view."""
        if not items:
            self._legend.hide()
            return
        self._legend.setText("<br>".join(f"<span style='color: rgb{tuple(c)}'>&#9632;</span>&nbsp;{t}"
                                         for c, t in items))
        self._place_legend()
        self._legend.show()
        self._legend.raise_()

    def begin(self, extent=1.0, grid=True, stars=True, sun_dir=(0.76, 0.48, 0.32)):
        self.clear()
        self._fitted = None
        self._pending_labels = []
        if getattr(self, "_label_overlay", None) is not None:
            self._label_overlay.set_labels([])
        self.set_legend(None)
        if getattr(self, "_hud", None) is not None:
            self._hud.hide()
        if getattr(self, "_earth_btn", None) is not None:
            self._earth_items = []
            self._earth_btn.hide()
        self.extent = extent
        self.sun_dir = sun_dir
        self._starfield = None
        if stars:
            try:
                from .planets import GLStarfieldItem
                sf = GLStarfieldItem(radius=max(extent * 28.0, 1.0))
                self.addItem(sf)
                self._starfield = sf
            except Exception:
                pass
        # Keep 3D space scenes clean without wireframe grids slicing through planets/trajectories
        self.setCameraPosition(distance=2.6 * extent, elevation=32, azimuth=-62)
        self.opts["center"] = pg.Vector(0, 0, 0)

    def line(self, pts, color=(255, 255, 255), width=1.5, alpha=1.0):
        pts = np.asarray(pts, float)
        if pts.ndim != 2 or len(pts) < 2:
            return None
        if pts.shape[1] == 2:
            pts = np.c_[pts, np.zeros(len(pts))]
        # one colour, or one row (r, g, b) per point
        color = np.asarray(color, float)
        color = rgba(tuple(color), alpha) if color.ndim == 1 else np.c_[color[:, :3] / 255.0, np.full(len(color), alpha)]
        it = gl.GLLinePlotItem(pos=pts[:, :3], color=color, width=width, antialias=True,
                               mode="line_strip")
        self.addItem(it)
        return it

    def lines(self, arcs, color, width=1.0, alpha=0.6):
        """Many polylines as one item (fast)."""
        segs = []
        for a in arcs:
            a = np.asarray(a, float)[:, :3]
            if len(a) > 1:
                segs.append(np.repeat(a, 2, axis=0)[1:-1])
        if not segs:
            return None
        it = gl.GLLinePlotItem(pos=np.vstack(segs), color=rgba(color, alpha), width=width, antialias=True,
                               mode="lines")
        self.addItem(it)
        return it

    def points(self, pts, color=(255, 255, 255), size=8.0):
        pts = np.atleast_2d(np.asarray(pts, float))
        if pts.shape[1] == 2:
            pts = np.c_[pts, np.zeros(len(pts))]
        it = gl.GLScatterPlotItem(pos=pts[:, :3], color=rgba(color), size=size, pxMode=True)
        self.addItem(it)
        return it

    def wide(self, planar=True):
        """How much farther the camera must be when the picture is wider than high: the angle of view is that of the width."""
        return min(2.0, max(1.0, self.width() / max(self.height(), 1))) if planar else 1.0

    def label(self, pos, text, color=(235, 240, 248), font_size: int = 12):
        p = np.asarray(pos, float)
        if p.size == 2:
            p = np.r_[p, 0.0]
        it = GLCrispLabelItem(pos=p[:3], text=str(text), color=color, font_size=font_size)
        self.addItem(it)
        return it

    def sphere(self, center, radius, color=(200, 200, 205), rows=40, cols=64,
               body=None, sun_dir=None, spin_deg=0.0, rings=None):
        pos = np.r_[np.asarray(center, float), [0.0] * (3 - len(center))][:3]
        if body is not None:
            try:
                from .planets import GLMinorBodyItem, GLPlanetItem, canonical_body, canonical_minor_body
                if canonical_body(body) is not None:
                    it = GLPlanetItem(
                        body=body, radius=float(radius), color=color[:3],
                        sun_dir=self.sun_dir if sun_dir is None else sun_dir,
                        spin_deg=spin_deg, rows=rows, cols=cols, rings=rings,
                    )
                    it.translate(*pos)
                    self.addItem(it)
                    return it
                if canonical_minor_body(body) is not None:
                    it = GLMinorBodyItem(
                        name=str(body), radius=float(radius),
                        sun_dir=self.sun_dir if sun_dir is None else sun_dir,
                        spin_deg=spin_deg,
                    )
                    it.translate(*pos)
                    self.addItem(it)
                    return it
            except Exception:
                pass
        md = gl.MeshData.sphere(rows=rows, cols=cols, radius=radius)
        it = gl.GLMeshItem(meshdata=md, smooth=True, color=rgba(color), shader="shaded", glOptions="opaque")
        it.translate(*pos)
        self.addItem(it)
        return it

    def surface(self, vertices, faces, color, alpha=0.25, normals=None):
        """A translucent surface, seen from both sides and lit from the side of the eye. Its rim, where it is seen edge on,
        is denser, so that its shape can be read. The layers are blended so that their order makes no difference."""
        md = gl.MeshData(vertexes=np.asarray(vertices, np.float32), faces=np.asarray(faces, np.uint32))
        if normals is not None:
            md._vertexNormals = np.asarray(normals, np.float32)
        it = gl.GLMeshItem(meshdata=md, smooth=True, color=rgba(color, alpha), shader=_glass_shader(),
                           glOptions={GL.GL_DEPTH_TEST: True, GL.GL_BLEND: True, GL.GL_CULL_FACE: False,
                                      "glBlendFunc": (GL.GL_ONE, GL.GL_ONE_MINUS_SRC_COLOR), "glDepthMask": (GL.GL_FALSE,)})
        paint = it.paint

        def paint_and_restore():
            paint()
            GL.glDepthMask(GL.GL_TRUE)
        it.paint = paint_and_restore
        it.setDepthValue(500)
        self.addItem(it)
        return it

    def minor_body(self, name, center, radius, *, sun_dir=None, spin_deg=0.0, show_coma=None):
        """Add a realistic 3D asteroid, irregular moon, or comet (real or procedural shape)."""
        pos = np.r_[np.asarray(center, float), [0.0] * (3 - len(center))][:3]
        from .planets import GLMinorBodyItem
        it = GLMinorBodyItem(
            name=str(name), radius=float(radius),
            sun_dir=self.sun_dir if sun_dir is None else sun_dir,
            spin_deg=spin_deg, show_coma=show_coma,
        )
        it.translate(*pos)
        self.addItem(it)
        return it

    def body(self, name, center, radius, color=(200, 200, 205), **kw):
        """Add a photo-textured planet, Moon, or Sun (falls back to shaded sphere)."""
        return self.sphere(center, radius, color=color, body=name, **kw)

    def spacecraft(self, pos, scale=None, dcm=None, color=(235, 188, 72), wing_color=(42, 118, 220), show_axes=True):
        """Add an attitude-driven 3D spacecraft model."""
        from .planets import GLSpacecraftItem
        sc = GLSpacecraftItem(
            scale=float(scale if scale is not None else 0.06 * self.extent),
            color=color, wing_color=wing_color, show_axes=show_axes,
        )
        sc.set_pose(pos, dcm)
        self.addItem(sc)
        return sc

    def sensor_cone(self, apex, boresight, half_angle_deg=22.0, body_radius=1.0,
                    color=(72, 224, 255), alpha=0.22):
        """Add a translucent 3D sensor cone + ground swath footprint projected onto a body sphere."""
        from .planets import GLSensorConeItem
        cone = GLSensorConeItem(half_angle_deg=half_angle_deg, body_radius=body_radius, color=color, alpha=alpha)
        cone.set_geometry(apex, boresight)
        self.addItem(cone)
        return cone

    def shadow_cone(self, body_radius=1.0, length=4.0, sun_dir=None):
        """Add a translucent 3D planetary umbra/penumbra shadow volume + golden Sun arrow."""
        from .planets import GLShadowConeItem
        sh = GLShadowConeItem(body_radius=body_radius, length=length,
                              sun_dir=self.sun_dir if sun_dir is None else sun_dir)
        self.addItem(sh)
        return sh

    def ground_track_3d(self, pts, body_radius=1.0, color=(255, 210, 95), width=2.0, alpha=0.85):
        """Project a 3D trajectory onto the surface of a central sphere at radius ``1.005 * body_radius``."""
        arr = np.asarray(pts, float)[:, :3]
        norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        proj = arr / norms * (1.005 * float(body_radius))
        return self.line(proj, color=color, width=width, alpha=alpha)

    def chase_camera(self, target_pos, distance=None):
        """Center camera on a moving spacecraft/body."""
        p = np.asarray(target_pos, float)
        self.opts["center"] = pg.Vector(float(p[0]), float(p[1]), float(p[2]))
        if distance is not None:
            self.setCameraPosition(distance=float(distance))

    def fit(self, pts, margin=1.12):
        """Centre the view on the points and step back until all of them are inside it, whatever its shape."""
        pts = np.asarray(pts, float)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        c = 0.5 * (pts.min(0) + pts.max(0))
        q = pts - c
        el, az = np.radians(self.opts["elevation"]), np.radians(self.opts["azimuth"])
        to_eye = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        right = np.array([-np.sin(az), np.cos(az), 0.0])
        up = np.cross(to_eye, right)
        w, h = self.free_size() if any(self.insets) else (self.width(), self.height())
        half = np.tan(np.radians(self.opts["fov"]) / 2)                     # fov is the horizontal angle
        half_up = half * (h / w if w > 200 and h > 100 else 0.7)            # a view not shown yet has no size
        near = q @ to_eye
        d = max(np.max(near + margin * np.abs(q @ right) / half), np.max(near + margin * np.abs(q @ up) / half_up))
        self.opts["center"] = pg.Vector(*c[:3])
        self.setCameraPosition(distance=float(d) if d > 0 else 2.6)
        self._fitted = (pts, margin, self._camera())

    def _camera(self):
        o = self.opts
        return (o["distance"], o["elevation"], o["azimuth"], o["fov"], *(o["center"][i] for i in range(3)))

    def _refit(self):
        """Fit again when the view changes its shape, unless the camera was moved since."""
        fitted = getattr(self, "_fitted", None)
        if fitted is not None and fitted[2] == self._camera():
            self.fit(fitted[0], fitted[1])


class LegendBelow(pg.LegendItem):
    """Legend in its own row under the axis, so that it never covers a curve."""

    def __init__(self):
        super().__init__(horSpacing=10, verSpacing=-4, labelTextColor=pg.getConfigOption("foreground"), labelTextSize="9pt")

    def updateSize(self):
        self.fit_columns()

    def fit_columns(self):
        """As many columns as the width of the plot allows."""
        n = len(self.items)
        parent = self.parentItem()
        if n and parent is not None:
            widest = max(lab.itemRect().width() for _s, lab in self.items) + 44         # of the text: the label itself is stretched
            # the width of the window counts: the plot itself grows with its legend
            room = min([parent.width()] + [v.viewport().width() for v in (self.scene().views() if self.scene() else [])])
            cols = int(np.clip((room - 70) // widest, 1, n))
            if cols != self.columnCount:
                self.setColumnCount(cols)
        self.updateGeometry()

    def mouseDragEvent(self, ev):
        ev.ignore()

    def paint(self, *_):
        pass


class _PlotItem(pg.PlotItem):
    """A plot whose title has the text colour of the theme."""

    def setTitle(self, title=None, **kw):
        kw["color"] = pg.getConfigOption("foreground")
        super().setTitle(title, **kw)


class Plot(pg.PlotWidget):
    def __init__(self, **kw):
        super().__init__(plotItem=_PlotItem(**kw))
        self._ink = pg.mkColor(pg.getConfigOption("foreground"))

    def theme_changed(self):
        """Background, axes, title and legend in the colours of the current theme."""
        self.setBackground(pg.getConfigOption("background"))
        pi = self.getPlotItem()
        for name in ("left", "bottom", "right", "top"):
            pi.getAxis(name).setPen()
            pi.getAxis(name).setTextPen()
        if pi.titleLabel.isVisible():
            pi.setTitle(pi.titleLabel.text, size=pi.titleLabel.opts.get("size", "10pt"))
        if pi.legend is not None:
            pi.legend.setLabelTextColor(pg.getConfigOption("foreground"))
            for _sample, label in pi.legend.items:
                label.setText(label.text)                  # the colour is used only when the text is set
        ink = pg.mkColor(pg.getConfigOption("foreground"))
        for it in pi.items:
            if isinstance(it, pg.TextItem) and it.color == self._ink:
                it.setColor(ink)
        self._ink = ink

    def addLegend(self, *_, **__):
        pi = self.getPlotItem()
        if pi.legend is None:
            pi.legend = LegendBelow()
            pi.layout.addItem(pi.legend, 4, 1)
        return pi.legend

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        leg = self.getPlotItem().legend if getattr(self, "plotItem", None) is not None else None
        if isinstance(leg, LegendBelow):
            leg.fit_columns()


class LogAxis(pg.AxisItem):
    """Logarithmic axis with plain numbers at 1, 2, 5, 10, 20, 50, …"""

    def logTickValues(self, lo, hi, size, std):
        dec = range(int(np.floor(lo)), int(np.ceil(hi)) + 1)
        if hi - lo > 7:                                            # many decades: every second or third
            n = int(np.ceil((hi - lo) / 6))
            return [(1.0, [float(d) for d in dec if d % n == 0 and lo <= d <= hi]), (None, [float(d) for d in dec if d % n and lo <= d <= hi])]
        steps = (1, 2, 5) if hi - lo < 3.5 else (1,)
        if hi - lo < 0.8:
            steps = tuple(range(1, 10))
        major = [d + np.log10(k) for d in dec for k in steps]
        minor = [d + np.log10(k) for d in dec for k in range(1, 10) if k not in steps]
        return [(1.0, [v for v in major if lo <= v <= hi]), (None, [v for v in minor if lo <= v <= hi])]

    def logTickStrings(self, values, scale, spacing):
        if spacing is None:
            return [""] * len(values)
        return [self._plain(10.0 ** float(v) * scale) for v in values]

    @staticmethod
    def _plain(q):
        if 1e-3 * 0.999 <= q < 1e6:
            return f"{q:,.0f}" if q >= 0.999 else f"{q:.3g}"
        m, e = f"{q:.0e}".split("e")
        power = "10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return power if m == "1" else f"{m}·{power}"


def plot2d(title="", xlabel="", ylabel="", equal=False, dates=False, logx=False):
    w = Plot(axisItems={"bottom": pg.DateAxisItem()} if dates else {"bottom": LogAxis("bottom")} if logx else None)
    pi = w.getPlotItem()
    pi.setTitle(title, color=(210, 215, 225), size="10pt")
    pi.setLabel("bottom", xlabel)
    pi.setLabel("left", ylabel)
    pi.showGrid(x=True, y=True, alpha=0.15)
    for ax in ("bottom", "left"):
        pi.getAxis(ax).enableAutoSIPrefix(False)
    if equal:
        w.setAspectLocked(True)
    if logx:
        w.setLogMode(x=True, y=False)
    from .provenance import install_export_action
    install_export_action(w)
    return w


_GT_TEX_CACHE: dict[str, np.ndarray | None] = {}


def draw_ground_track_map(plot, body_name: str = "earth"):
    """Draw an equirectangular planetary/Earth map backdrop + 30° graticule on a 2D ground-track plot."""
    from pathlib import Path
    key = str(body_name or "earth").strip().lower()
    if key not in _GT_TEX_CACHE:
        arr = None
        try:
            from PIL import Image
            tex_dir = Path(__file__).resolve().parent.parent / "data" / "textures"
            cand_map = {
                "earth": ["earth_day.jpg", "earth.jpg"],
                "moon": ["moon.jpg"],
                "mars": ["mars.jpg"],
                "venus": ["venus.jpg"],
                "mercury": ["mercury.jpg"],
                "jupiter": ["jupiter.jpg"],
                "saturn": ["saturn.jpg"],
            }
            for fname in cand_map.get(key, [f"{key}.jpg"]):
                p = tex_dir / fname
                if p.is_file():
                    im = Image.open(p).convert("RGB").resize((720, 360), Image.Resampling.BILINEAR)
                    # Dim gently so bright cyan/gold ground tracks stand out crisply
                    a = np.asarray(im, dtype=np.float32) * 0.56
                    # PyQtGraph ImageItem expects (W, H, 3) with y=0 at bottom (-90 deg)
                    arr = np.transpose(a[::-1, :, :], (1, 0, 2)).astype(np.uint8)
                    break
        except Exception:
            arr = None
        _GT_TEX_CACHE[key] = arr

    arr = _GT_TEX_CACHE.get(key)
    if arr is not None:
        img = pg.ImageItem(arr)
        img.setRect(QtCore.QRectF(-180.0, -90.0, 360.0, 180.0))
        img.setZValue(-20)
        plot.addItem(img)
    # Clean 30° lat/lon graticule + Equator & Prime Meridian
    grat_pen = pg.mkPen((180, 210, 245, 42), width=0.8)
    eq_pen = pg.mkPen((180, 215, 255, 85), width=1.1, style=QtCore.Qt.DashLine)
    for lon in range(-150, 180, 30):
        it = pg.InfiniteLine(pos=lon, angle=90, pen=eq_pen if lon == 0 else grat_pen)
        it.setZValue(-10)
        plot.addItem(it)
    for lat in range(-60, 90, 30):
        it = pg.InfiniteLine(pos=lat, angle=0, pen=eq_pen if lat == 0 else grat_pen)
        it.setZValue(-10)
        plot.addItem(it)
    plot.setXRange(-180.0, 180.0, padding=0.0)
    plot.setYRange(-90.0, 90.0, padding=0.0)


def polylines(plot, arcs, color, width=1.0, name=None):
    """Many 2D polylines as one item (NaN-separated)."""
    arcs = [np.asarray(a, float) for a in arcs if len(a) > 1]
    if not arcs:
        return None
    xy = np.vstack([np.vstack([a[:, :2], [np.nan, np.nan]]) for a in arcs])
    return plot.plot(xy[:, 0], xy[:, 1], pen=pen(color, width), connect="finite", name=name)


def pen(color, width=1.5, style=None):
    p = pg.mkPen(QtGui.QColor(*color) if isinstance(color, tuple) else color, width=width)
    if style == "dash":
        p.setStyle(QtCore.Qt.DashLine)
    return p


def heatmap(plot: pg.PlotWidget, Z, x, y, cmap="viridis", label="", levels=None):
    """Image of Z[i, j] over x[i], y[j] with a colour bar (NaN shown blank)."""
    plot.clear()
    Z = np.asarray(Z, float)
    lv = levels or (np.nanpercentile(Z, 1), np.nanpercentile(Z, 95))
    img = pg.ImageItem(np.where(np.isfinite(Z), Z, np.nan))
    img.setRect(QtCore.QRectF(x[0], y[0], x[-1] - x[0], y[-1] - y[0]))
    cm = pg.colormap.get(cmap)
    img.setColorMap(cm)
    img.setLevels(lv)
    plot.addItem(img)
    pi = plot.getPlotItem()
    if getattr(plot, "_bar", None) is None:
        plot._bar = pg.ColorBarItem(values=lv, colorMap=cm, label=label, interactive=False)
        plot._bar.setImageItem(img, insert_in=pi)
    else:
        plot._bar.setLevels(lv)
        plot._bar.setImageItem(img)
    return img


class Table(QtWidgets.QTableWidget):
    def __init__(self, headers, parent=None):
        super().__init__(0, len(headers), parent)
        self.setHorizontalHeaderLabels(headers)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setStretchLastSection(True)
        self.setAlternatingRowColors(True)
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)

    def as_rows(self):
        heads = [self.horizontalHeaderItem(j).text() if self.horizontalHeaderItem(j) else "" for j in
                 range(self.columnCount())]
        rows = [[self.item(i, j).text() if self.item(i, j) else "" for j in range(self.columnCount())]
                for i in range(self.rowCount())]
        return heads, rows

    def copy_all(self):
        heads, rows = self.as_rows()
        txt = "\n".join("\t".join(r) for r in [heads] + rows)
        QtWidgets.QApplication.clipboard().setText(txt)
        return txt

    def export_csv(self, path=None):
        import csv
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export table", "table.csv", "CSV (*.csv)")
            if not path:
                return None
        heads, rows = self.as_rows()
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(heads)
            w.writerows(rows)
        return path

    def _menu(self, pos):
        m = QtWidgets.QMenu(self)
        m.addAction("Copy table (tab-separated)", self.copy_all)
        m.addAction("Export CSV…", self.export_csv)
        m.exec(self.mapToGlobal(pos))

    def fill(self, rows, colors=None):
        self.setRowCount(0)
        for i, row in enumerate(rows):
            self.insertRow(i)
            for j, v in enumerate(row):
                it = QtWidgets.QTableWidgetItem(v if isinstance(v, str) else f"{v:.3f}" if isinstance(v, float) else str(v))
                if colors and colors[i]:
                    it.setForeground(QtGui.QColor(*colors[i]))
                self.setItem(i, j, it)
        self.resizeColumnsToContents()


def _bar_parts(row, extra):
    """The widgets of the two rows of controls, for a TimeBar."""
    take = lambda q: [(q.itemAt(i).widget(), q.stretch(i)) for i in range(q.count()) if q.itemAt(i).widget() is not None]  # noqa: E731
    return take(row), [w for w, _ in take(extra)]


class Animation(QtWidgets.QWidget):
    """A 3D scene with a time axis: bodies and a spacecraft moving along
    precomputed paths, with play/pause, speed and a time slider.

    load(t, sc, bodies, ...): t (N,) times, sc (N, 3) spacecraft positions
    (display units), bodies: list of dict(name, pos (N, 3) or (3,), color,
    size [px] or sphere [radius in display units]); static(scene) draws fixed
    items (orbits, full path); info(i) -> text for the overlay.
    follow(other) puts away the time axis of this one: it shows the frame of the other."""
    frame_changed = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.scene = Scene3D()
        v.addWidget(self.scene, 1)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 4)
        self.play = QtWidgets.QPushButton("▶")
        self.play.setFixedWidth(40)
        self.play.clicked.connect(self.toggle)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self._slid)
        self.speed = QtWidgets.QComboBox()
        self.speed.setToolTip("animation speed")
        self.when = QtWidgets.QLabel("")
        self.when.setMinimumWidth(170)
        bar.addWidget(self.play)
        bar.addWidget(self.slider, 1)
        bar.addWidget(self.when)
        bar.addWidget(self.speed)
        # Camera Focus / Follow / Zoom / Reset / Export row
        cbar = QtWidgets.QHBoxLayout()
        cbar.setContentsMargins(6, 0, 6, 4)
        cbar.setSpacing(6)
        cbar.addWidget(QtWidgets.QLabel("Focus:"))
        self.focus_combo = QtWidgets.QComboBox()
        self.focus_combo.setMinimumWidth(135)
        self.focus_combo.setToolTip("Choose the spacecraft, a celestial body, or the whole system to frame/follow")
        self.focus_combo.addItem("Whole System", ("system", -1))
        self.focus_combo.currentIndexChanged.connect(self._on_focus_changed)
        cbar.addWidget(self.focus_combo)
        self.follow_chk = QtWidgets.QCheckBox("Follow")
        self.follow_chk.setToolTip("Keep camera smoothly centered on the selected target while preserving your zoom and view angle")
        self.follow_chk.toggled.connect(lambda _on: self._apply_camera_focus(zoom=False))
        cbar.addWidget(self.follow_chk)
        self.zoom_btn = QtWidgets.QPushButton("Zoom")
        self.zoom_btn.setToolTip("Center and zoom closely onto the selected target")
        self.zoom_btn.clicked.connect(lambda: self._apply_camera_focus(zoom=True))
        cbar.addWidget(self.zoom_btn)
        self.reset_cam_btn = QtWidgets.QPushButton("Reset")
        self.reset_cam_btn.setToolTip("Restore whole-system camera view")
        self.reset_cam_btn.clicked.connect(self.reset_camera)
        cbar.addWidget(self.reset_cam_btn)
        cbar.addStretch(1)
        self.export_btn = QtWidgets.QPushButton("Export…")
        self.export_btn.setToolTip("Export this 3D animation as an animated GIF or MP4 video")
        self.export_btn.clicked.connect(self.export_movie)
        cbar.addWidget(self.export_btn)
        self.time_bar = TimeBar(self, *_bar_parts(bar, cbar))
        self._bars = [self.time_bar]
        self.overlay = QtWidgets.QLabel(self.scene)
        self.overlay.setStyleSheet(
            "background: rgba(11,16,28,205); color: #e8eef8; padding: 7px 11px; "
            "border: 1px solid rgba(94,148,220,70); border-radius: 7px; "
            "font-family: Menlo, monospace; font-size: 12px;"
        )
        self.overlay.hide()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._tick)
        self.t = None
        self._pos = 0.0

    def follow(self, other):
        for w in self._bars:
            w.hide()
        other.frame_changed.connect(self.set_frame)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_overlay()

    def _place_overlay(self):
        le, _, ri, _ = self.scene.insets
        self.scene.set_insets(bottom=self.time_bar.place(le, ri, self.width(), self.height()))
        self.overlay.adjustSize()
        x, y, lg = max(10, self.scene.width() - self.overlay.width() - 10 - ri), 10, self.scene._legend
        if not lg.isHidden() and x < lg.x() + lg.width() + 8:                 # no room beside the legend: above the time bar
            x, y = lg.x(), max(10, self.scene.height() - self.scene.insets[3] - self.overlay.height() - 8)
        self.overlay.move(x, y)

    def load(self, t, sc, bodies, *, static=None, extent=1.0, info=None, fmt_time=str, speeds=(("1×", 1.0),),
             sc_color=(255, 255, 255), trail_color=(255, 200, 90), grid=True, fit=None, start=0, speed_index=0,
             trail=None, by_frame=False, trail_width=2.5):
        """trail: how much of the path behind the spacecraft is bright, in units of t (None: all of it).
        by_frame: each frame takes the same time on screen, whatever the time between them."""
        self.stop()
        self._window, self._by_frame = trail, by_frame
        self.t, self.sc = np.asarray(t, float), np.asarray(sc, float)
        self.info, self.fmt_time = info, fmt_time
        s = self.scene
        s.begin(extent, grid=grid)
        if static:
            static(s)
        self._has_origin_sun = any(getattr(it, "body_key", None) == "sun" for it in s.items)
        self._bodies = []
        self._body_meta = []
        for b in bodies:
            pos = np.asarray(b["pos"], float)
            moving = pos.ndim == 2
            p0 = pos[0] if moving else pos
            if b.get("sphere"):
                bname = b.get("body", b.get("name"))
                it = s.sphere(p0, b["sphere"], b["color"], body=bname)
            else:
                it = s.points(p0, b["color"], b.get("size", 10))
            lab = s.label(p0, b["name"], b.get("label_color", (220, 225, 235))) if b.get("name") else None
            self._bodies.append((it, lab, pos if moving else None, b.get("sphere"), b.get("label_offset", 0.0)))
            self._body_meta.append(dict(name=str(b.get("name") or b.get("body") or f"Body {len(self._body_meta)+1}"),
                                        pos=pos, moving=moving, radius=float(b.get("sphere") or 0.0)))
        self._trail = gl.GLLinePlotItem(pos=self.sc[:1], color=rgba(trail_color), width=trail_width, antialias=True,
                                        mode="line_strip")
        s.addItem(self._trail)
        self._sc = s.points(self.sc[0], sc_color, 9)
        self._default_fit = fit
        self._default_extent = float(extent)
        if fit is not None:
            s.fit(fit)
        # Populate Camera Focus targets
        self.focus_combo.blockSignals(True)
        self.focus_combo.clear()
        self.focus_combo.addItem("Whole System", ("system", -1))
        self.focus_combo.addItem("Spacecraft", ("sc", -1))
        for idx, bm in enumerate(self._body_meta):
            self.focus_combo.addItem(bm["name"], ("body", idx))
        self.focus_combo.setCurrentIndex(0)
        self.focus_combo.blockSignals(False)
        self.follow_chk.blockSignals(True)
        self.follow_chk.setChecked(False)
        self.follow_chk.blockSignals(False)
        self.speed.blockSignals(True)
        self.speed.clear()
        for name, val in speeds:
            self.speed.addItem(name, val)
        self.speed.setCurrentIndex(min(speed_index, len(speeds) - 1))
        self.speed.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(self.t) - 1)
        self.slider.blockSignals(False)
        self.set_frame(start)

    def set_frame(self, i, _tick=False):
        if self.t is None:
            return
        i = int(np.clip(i, 0, len(self.t) - 1))
        if not _tick:
            self._pos = float(i)
        for it, lab, pos, sph, off in self._bodies:
            if pos is None:
                continue
            p = pos[i]
            if sph:
                it.resetTransform()
                it.translate(*p)
                if hasattr(it, "set_sun_dir") and np.linalg.norm(p) > 0.05 * self.scene.extent and self._has_origin_sun:
                    it.set_sun_dir(-p)
            else:
                it.setData(pos=p[None, :])
            if lab is not None:
                lab.setData(pos=p + [0, 0, off])
        j = 0 if self._window is None else int(np.searchsorted(self.t, self.t[i] - self._window))
        self._trail.setData(pos=self.sc[j: i + 1] if i > j else self.sc[i: i + 1])
        self._sc.setData(pos=self.sc[i][None, :])
        self.when.setText(self.fmt_time(self.t[i]))
        if self.info:
            self.overlay.setText(self.info(i))
            self.overlay.show()
            self._place_overlay()
        if self.slider.value() != i:
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
        if getattr(self, "follow_chk", None) is not None and self.follow_chk.isChecked():
            self._apply_camera_focus(zoom=False, frame_idx=i)
        self.frame_changed.emit(i)

    def _target_pos_and_radius(self, frame_idx=None):
        if self.t is None:
            return None, self.scene.extent
        i = int(np.clip(self.slider.value() if frame_idx is None else frame_idx, 0, len(self.t) - 1))
        kind, idx = self.focus_combo.currentData() or ("system", -1)
        if kind == "sc":
            return np.asarray(self.sc[i], float)[:3], max(0.08 * self.scene.extent, 1e-4)
        if kind == "body" and 0 <= idx < len(getattr(self, "_body_meta", [])):
            bm = self._body_meta[idx]
            p = bm["pos"][i] if bm["moving"] else bm["pos"]
            r = bm["radius"] if bm["radius"] > 0 else 0.06 * self.scene.extent
            return np.asarray(p, float)[:3], max(r, 1e-5)
        return None, self.scene.extent

    def _on_focus_changed(self, *_):
        kind, _ = self.focus_combo.currentData() or ("system", -1)
        if kind == "system":
            self.follow_chk.setChecked(False)
            self.reset_camera()
        else:
            self._apply_camera_focus(zoom=False)

    def _apply_camera_focus(self, *, zoom: bool = False, frame_idx=None):
        p, r = self._target_pos_and_radius(frame_idx)
        if p is None:
            if zoom:
                self.reset_camera()
            return
        self.scene.opts["center"] = pg.Vector(float(p[0]), float(p[1]), float(p[2]))
        if zoom:
            self.scene.setCameraPosition(distance=max(5.5 * r, 0.08 * self.scene.extent))
        self.scene.update()

    def reset_camera(self):
        self.follow_chk.blockSignals(True)
        self.follow_chk.setChecked(False)
        self.follow_chk.blockSignals(False)
        self.focus_combo.blockSignals(True)
        self.focus_combo.setCurrentIndex(0)
        self.focus_combo.blockSignals(False)
        if getattr(self, "_default_fit", None) is not None:
            self.scene.fit(self._default_fit)
        else:
            ext = float(getattr(self, "_default_extent", self.scene.extent))
            self.scene.opts["center"] = pg.Vector(0, 0, 0)
            self.scene.setCameraPosition(distance=2.6 * ext, elevation=32, azimuth=-62)
        self.scene.update()

    def export_movie(self):
        if self.t is None or len(self.t) < 2:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export 3D Animation", "halo_animation.gif", "Animated GIF (*.gif);;MP4 Video (*.mp4)"
        )
        if not path:
            return
        was_playing = self.timer.isActive()
        self.stop()
        n_out = min(120, len(self.t))
        idxs = np.linspace(0, len(self.t) - 1, n_out).astype(int)
        export_animation(self.scene, lambda k: self.set_frame(int(idxs[k])), n_out, path, fps=20)
        if was_playing:
            self.toggle()

    def _slid(self, i):
        self.set_frame(i)

    def toggle(self):
        if self.timer.isActive():
            self.stop()
        else:
            if self.t is not None and self._pos >= len(self.t) - 1:
                self._pos = 0.0
            self.timer.start()
            self.play.setText("❚❚")

    def stop(self):
        self.timer.stop()
        self.play.setText("▶")

    def _tick(self):
        """speed = time units per second of wall clock (frames per second with by_frame)."""
        if self.t is None:
            return
        step = float(self.speed.currentData() or 1.0) * self.timer.interval() / 1000.0
        if self._by_frame:
            self._pos += step
        else:                                       # the points need not be equally spaced in time
            frames = np.arange(len(self.t))
            now = np.interp(self._pos, frames, self.t) + step
            self._pos = float(np.interp(now, self.t, frames))
        if self._pos >= len(self.t) - 1:
            self._pos = len(self.t) - 1
            self.stop()
        self.set_frame(int(self._pos), _tick=True)

    def hideEvent(self, e):
        self.stop()
        super().hideEvent(e)


# ------------------------------------------------------------- periodic orbits
def zero_velocity_lines(mu, C, xlim, ylim, n=260):
    """Zero-velocity curves at Jacobi constant C in the x-y plane, as 3D polylines."""
    try:
        import contourpy
    except ImportError:
        return []
    x, y = np.linspace(*xlim, n), np.linspace(*ylim, n)
    X, Y = np.meshgrid(x, y)
    r1, r2 = np.hypot(X + mu, Y), np.hypot(X - 1 + mu, Y)
    Z = X**2 + Y**2 + 2 * (1 - mu) / np.maximum(r1, 1e-6) + 2 * mu / np.maximum(r2, 1e-9) - C
    return [np.c_[a, np.zeros(len(a))] for a in contourpy.contour_generator(x, y, Z).lines(0.0) if len(a) > 3]


def stability_color(nu):
    """Green inside |nu| < 1, then yellow to red with log10 |nu|."""
    a = abs(nu) if np.isfinite(nu) else 1e6
    if a < 1:
        return (90, 220, 120)
    s = min(np.log10(a) / 4.0, 1.0)
    return (255, int(225 - 150 * s), int(90 - 10 * s))


class OrbitPlayer(QtWidgets.QWidget):
    """Animated periodic orbits of a CR3BP: the rotating frame on the left and
    an inertial frame on the right, on one clock.

    Propagate:        a spacecraft on one orbit, repeating;
    Sweep the family: the orbit changing shape along its family;
    Manifold flow:    arcs of the invariant manifolds flowing with time.

    set_orbit / set_family / set_flow hand over the data; nothing is drawn
    until the widget is on screen."""
    memberShown = QtCore.Signal(int)
    MODES = ["Propagate", "Sweep the family", "Manifold flow"]
    SPEEDS = (("Slow", 24.0), ("Normal", 12.0), ("Fast", 5.0))        # seconds per cycle

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.split = QtWidgets.QSplitter()
        self.rot, self.ine = Scene3D(), Scene3D()
        for s, t in ((self.rot, "Rotating frame"), (self.ine, "Inertial frame")):
            box = QtWidgets.QWidget()
            bv = QtWidgets.QVBoxLayout(box)
            bv.setContentsMargins(0, 0, 0, 0)
            lab = QtWidgets.QLabel(t)
            lab.setObjectName("section")
            lab.setContentsMargins(8, 4, 0, 0)
            bv.addWidget(lab)
            bv.addWidget(s, 1)
            s._title, s._box = lab, box
            self.split.addWidget(box)
        self.split.setSizes([700, 500])
        v.addWidget(self.split, 1)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 4)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(self.MODES)
        self.mode.currentIndexChanged.connect(self._mode_chosen)
        self.play = QtWidgets.QPushButton("▶")
        self.play.setFixedWidth(40)
        self.play.clicked.connect(self.toggle)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self._slid)
        self.when = QtWidgets.QLabel("")
        self.when.setMinimumWidth(150)
        self.speed = QtWidgets.QComboBox()
        for n, d in self.SPEEDS:
            self.speed.addItem(n, d)
        self.speed.setCurrentIndex(1)
        self.center = QtWidgets.QComboBox()
        self.center.setToolTip("centre of the inertial view")
        self.center.activated.connect(self._center_chosen)
        self.show_ine = QtWidgets.QCheckBox("Inertial view")
        self.show_ine.setChecked(True)
        self.show_ine.toggled.connect(lambda *_: self._refresh())
        self.loop = QtWidgets.QCheckBox("Repeat")
        self.loop.setChecked(True)
        for w in (self.mode, self.play):
            bar.addWidget(w)
        bar.addWidget(self.slider, 1)
        for w in (self.when, self.speed, self.show_ine):
            bar.addWidget(w)
        # OrbitPlayer camera focus & export bar
        cbar = QtWidgets.QHBoxLayout()
        cbar.setContentsMargins(6, 0, 6, 4)
        cbar.setSpacing(6)
        for w in (self.loop, QtWidgets.QLabel("Inertial view about"), self.center):
            cbar.addWidget(w)
        cbar.addWidget(QtWidgets.QLabel("Focus:"))
        self.focus_combo = QtWidgets.QComboBox()
        self.focus_combo.setMinimumWidth(130)
        self.focus_combo.addItems(["Whole Orbit", "Spacecraft", "Primary 1", "Primary 2"])
        self.focus_combo.currentIndexChanged.connect(lambda *_: self._apply_focus(zoom=False))
        cbar.addWidget(self.focus_combo)
        self.follow_chk = QtWidgets.QCheckBox("Follow")
        self.follow_chk.setToolTip("Track the selected object in the rotating view without resetting your zoom or angle")
        self.follow_chk.toggled.connect(lambda *_: self._apply_focus(zoom=False))
        cbar.addWidget(self.follow_chk)
        zbtn = QtWidgets.QPushButton("Zoom")
        zbtn.clicked.connect(lambda: self._apply_focus(zoom=True))
        cbar.addWidget(zbtn)
        rbtn = QtWidgets.QPushButton("Reset")
        rbtn.clicked.connect(self._reset_view)
        cbar.addWidget(rbtn)
        cbar.addStretch(1)
        ebtn = QtWidgets.QPushButton("Export…")
        ebtn.clicked.connect(self.export_movie)
        cbar.addWidget(ebtn)
        self.time_bar = TimeBar(self, *_bar_parts(bar, cbar))
        self.overlay = QtWidgets.QLabel(self.rot)
        self.overlay.setStyleSheet(
            "background: rgba(11,16,28,205); color: #e8eef8; padding: 7px 11px; "
            "border: 1px solid rgba(94,148,220,70); border-radius: 7px; "
            "font-family: Menlo, monospace; font-size: 12px;"
        )
        self.overlay.hide()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._tick)
        self.autoplay = True
        self.ask_flow = None                              # computes the manifolds when their mode is chosen and there are none
        self._notice = QtWidgets.QLabel(self)
        self._notice.setObjectName("glass_note")
        self._notice.setAlignment(QtCore.Qt.AlignCenter)
        self._notice.setStyleSheet("background: rgba(11,16,28,225); color: #e8eef8; padding: 12px 18px; "
                                   "border: 1px solid rgba(94,148,220,110); border-radius: 9px;")
        self._notice.hide()
        self.reset()

    def _mode_chosen(self, k):
        self.say("")
        if k == 2 and self.flow is None and self.ask_flow is not None:
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(0)
            self.mode.blockSignals(False)
            self.ask_flow()
            return
        self._refresh()

    def say(self, text):
        """A message in the middle of the view; an empty text takes it away."""
        self._notice.setText(text)
        self._notice.setVisible(bool(text))
        self._place()

    def _center_chosen(self, *_):
        self._auto_center = False
        self._refresh()

    # ---- data
    def reset(self, message=""):
        """No data (a new system or a new search)."""
        self.stop()
        self.m = self.orbit = self.family = self.flow = None
        self._n, self._pos, self._cycle, self._dirty = 0, 0.0, 0, False
        for s in (self.rot, self.ine):
            s.begin(1.0, grid=False)
        self.overlay.setVisible(bool(message))
        self.overlay.setText(message)
        self._place()
        self._modes()

    def set_orbit(self, model, T, X, *, label="", C=None, color=(255, 200, 90), period_days=None):
        """One orbit: times T [TU] and rotating states X over one period."""
        n = int(np.clip(len(T), 900, 2400))
        t = np.linspace(T[0], T[-1], n)                   # uniform clock; the drawn curve keeps the dense samples
        S = np.column_stack([np.interp(t, T, X[:, k]) for k in range(6)])
        self.say("")
        self.m = model
        self.orbit = dict(t=t, X=S, curve=np.asarray(X)[:, :3], label=label, C=C, color=color)
        self._modes()
        self._refresh(restart=True)

    def set_family(self, members, show=True):
        """members: dicts with T, X (n, 6), text (overlay) and nu (colour)."""
        self.family = list(members) if members else None
        self._modes()
        if self.family and show:
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(1)
            self.mode.blockSignals(False)
        self._refresh(restart=True)

    def set_flow(self, arcs, t_max_days, show=True):
        """arcs: dicts with P (n_arcs, n_t, 3) in time order, color and name."""
        self.flow = dict(arcs=arcs, days=t_max_days) if arcs else None
        self._modes()
        if self.flow and show:
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(2)
            self.mode.blockSignals(False)
        self._refresh(restart=True)

    def _modes(self):
        """Grey out the modes without data."""
        have = (self.orbit is not None, bool(self.family), self.flow is not None or (self.ask_flow is not None and self.orbit is not None))
        for i, ok in enumerate(have):
            self.mode.model().item(i).setEnabled(ok)
        if not have[self.mode.currentIndex()]:
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(0)
            self.mode.blockSignals(False)
        if self.m is not None:
            names = [p.title() for p in self.m.primaries]
            if [self.center.itemText(i) for i in range(self.center.count())] != names:
                self.center.blockSignals(True)
                self.center.clear()
                self.center.addItems(names)
                self.center.blockSignals(False)
                self._auto_center = True

    # ---- drawing
    def _refresh(self, restart=False):
        self._dirty = True
        if restart:
            self._pos, self._cycle = 0.0, 0
        if self.isVisible():
            self._build()
            if restart and self.autoplay and self._n:
                self.start()

    def showEvent(self, e):
        super().showEvent(e)
        if self._dirty:
            QtCore.QTimer.singleShot(0, lambda: self._refresh(restart=True))

    def _bodies(self):
        from ..constants import RADIUS
        from .theme import BODY_COLORS as COLORS
        m = self.m
        return [(x, p, COLORS.get(p, (200, 200, 205)), RADIUS.get(p, 0.0) / m.lstar)
                for x, p in ((-m.mu, m.primaries[0]), (1 - m.mu, m.primaries[1]))]

    @staticmethod
    def _body(s, pos, name, color, radius, ext, min_dist=None):
        """A body as a photo-textured sphere at true size (or legible minimum without piercing trajectories)."""
        legible = 0.024 * ext if name in ("SUN", "EARTH", "JUPITER", "SATURN") else 0.015 * ext
        vis_r = radius if radius > 0.014 * ext else legible
        if min_dist is not None and min_dist > radius > 0.0:
            # Physically non-impacting trajectory: never inflate the drawn sphere past the orbit's periapsis!
            vis_r = max(radius, min(vis_r, 0.78 * float(min_dist)))
        elif min_dist is not None and min_dist > 0.0 and radius <= 0.0:
            vis_r = min(vis_r, 0.78 * float(min_dist))
        it = s.sphere(pos, vis_r, color, body=name)
        lab = s.label(np.asarray(pos, float) + [0, 0.02 * ext, vis_r + 0.025 * ext], name.title())
        return it, lab

    def _build(self):
        self._dirty = False
        if self.m is None:
            return
        k = self.mode.currentIndex()
        m, mu = self.m, self.m.mu
        if k == 1:
            curves = [np.asarray(f["X"])[:, :3] for f in self.family]
        elif k == 2:
            curves = [a["P"].reshape(-1, 3) for a in self.flow["arcs"]]
            if self.orbit is not None:
                curves.append(self.orbit["curve"])
        else:
            curves = [self.orbit["curve"]]
        pts = np.vstack(curves)
        x2 = np.array([1 - mu, 0, 0])
        d1, d2 = np.linalg.norm(pts - [-mu, 0, 0], axis=1), np.linalg.norm(pts - x2, axis=1)
        local = d2.max() < 0.35                                       # stays near the secondary
        box = [pts] + ([x2[None]] if d2.min() < 1.5 * np.ptp(pts, axis=0).max() else []) + ([] if local else [[[-mu, 0, 0]]])
        box = np.vstack(box)
        span = max(float(np.ptp(box, axis=0).max()) / 2, 1e-6)
        cen = 0.5 * (box.min(0) + box.max(0))
        planar = np.abs(pts[:, 2]).max() < 1e-6
        if getattr(self, "_auto_center", True):
            self.center.blockSignals(True)
            self.center.setCurrentIndex(1 if local else 0)
            self.center.blockSignals(False)
        s = self.rot
        s.begin(span, grid=False)
        for idx_b, (x, p, c, r) in enumerate(self._bodies()):
            if abs(x - cen[0]) < 1.6 * span:
                d_min = float(d1.min() if idx_b == 0 else d2.min())
                self._body(s, [x, 0, 0], p, c, r, span, min_dist=d_min)
        lim = 2.2 * span
        for n, q in m.lagrange_points().items():
            if np.abs(q - cen).max() < 1.5 * span:
                s.points(q, (255, 90, 200), 5)
                s.label(q + [0, 0, 0.015 * span], n, (255, 150, 220))
        C = self.orbit["C"] if self.orbit is not None and k != 1 else None
        legend = []
        if C is not None and planar:
            zl = zero_velocity_lines(mu, C, (cen[0] - lim, cen[0] + lim), (cen[1] - lim, cen[1] + lim))
            s.lines(zl, (130, 140, 165), 1.2, 0.55)
            legend.append(((130, 140, 165), f"zero-velocity curve at C = {C:.6g}"))
        ine_on = self.show_ine.isChecked() and k != 2
        self.ine._box.setVisible(ine_on)
        self.center.setVisible(ine_on)
        self.loop.setVisible(k == 0)
        if k == 0:
            o = self.orbit
            s.line(o["curve"], o["color"], 2.2, 0.7)
            self._trail = s.line(o["X"][:2, :3], o["color"], 4.0)
            self._sc = s.points(o["X"][0, :3], (255, 255, 255), 10)
            legend.insert(0, (o["color"], o["label"] or "orbit"))
            self._n = len(o["t"])
        elif k == 1:
            fam = self.family
            for f in fam[:: max(len(fam) // 14, 1)]:
                s.line(np.asarray(f["X"])[:, :3], f.get("rgb") or stability_color(f["nu"]), 1.0, 0.32)
            self._line = s.line(np.asarray(fam[0]["X"])[:, :3], (255, 255, 255), 3.0)
            self._n = len(fam)
            legend += fam[0].get("scale", [((90, 220, 120), "stable"), ((255, 225, 90), "weakly unstable"), ((255, 75, 80), "strongly unstable")])
        else:
            self._clouds = []
            for a in self.flow["arcs"]:
                s.lines(list(a["P"]), a["color"], 1.0, 0.18)
                self._clouds.append((s.points(a["P"][:, 0], a["color"], 5), a["P"]))
                legend.append((a["color"], a["name"]))
            if self.orbit is not None:
                s.line(self.orbit["curve"], (90, 200, 255), 3)
            self._n = max(a["P"].shape[1] for a in self.flow["arcs"])
        s.set_legend(legend)
        self._default_cen = cen.copy()
        self._default_span = float(span)
        self._default_planar = bool(planar)
        s.opts["center"] = pg.Vector(*cen)
        s.setCameraPosition(distance=2.5 * span * s.wide(planar), elevation=90 if planar else 28, azimuth=-90)
        # Update focus labels with real primary names
        if self.m is not None:
            self.focus_combo.blockSignals(True)
            self.focus_combo.setItemText(2, self.m.primaries[0].title())
            self.focus_combo.setItemText(3, self.m.primaries[1].title())
            self.focus_combo.blockSignals(False)
        if ine_on:
            self._build_inertial(pts, span, planar, k)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(self._n - 1, 0))
        self.slider.blockSignals(False)
        self._pos = min(self._pos, max(self._n - 1, 0))
        self.set_frame(int(self._pos))

    def _build_inertial(self, pts, span, planar, k):
        s, b = self.ine, self._bodies()
        c, other = (0, 1) if self.center.currentIndex() <= 0 else (1, 0)
        self._c = np.array([b[c][0], 0, 0])
        ext = max(float(np.linalg.norm(pts - self._c, axis=1).max()), 1e-6)
        s.begin(ext, grid=False)
        s._title.setText(f"Inertial frame, centred on {b[c][1].title()}")
        d_c = float(np.linalg.norm(pts - self._c, axis=1).min())
        self._body(s, [0, 0, 0], b[c][1], b[c][2], b[c][3], ext, min_dist=d_c)
        self._other = None
        if ext > 0.6:                                      # the other body's orbit is in view
            th = np.linspace(0, 2 * np.pi, 240)
            s.line(np.c_[np.cos(th), np.sin(th), 0 * th], b[other][2], 1.0, 0.35)
            side = 1.0 if other == 1 else -1.0
            dot = s.points([side, 0, 0], b[other][2], 10)
            self._other = (dot, side, s.label([side, 0, 0.03 * ext], b[other][1].title()))
            ext = max(ext, 1.0)
        col = self.orbit["color"] if (k == 0) else (255, 255, 255)
        z = np.zeros((2, 3))
        self._trail_i = s.line(z, col, 3.2)
        self._sc_i = s.points(z[0], (255, 255, 255), 9)
        self._sc_i.setVisible(k == 0)
        s.opts["center"] = pg.Vector(0, 0, 0)
        s.setCameraPosition(distance=2.5 * ext * s.wide(planar), elevation=90 if planar else 35, azimuth=-90)

    def _to_inertial(self, t, X):
        p = np.asarray(X)[:, :3] - self._c
        co, si = np.cos(t), np.sin(t)
        return np.column_stack([co * p[:, 0] - si * p[:, 1], si * p[:, 0] + co * p[:, 1], p[:, 2]])

    def set_frame(self, i):
        if not self._n or self.m is None or self._dirty:
            return
        i = int(np.clip(i, 0, self._n - 1))
        k = self.mode.currentIndex()
        {0: self._frame_orbit, 1: self._frame_family, 2: self._frame_flow}[k](i)
        self._place()
        if self.slider.value() != i:
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
        if getattr(self, "follow_chk", None) is not None and self.follow_chk.isChecked():
            self._apply_camera_focus(zoom=False, frame_idx=i)

    def _target_pos_and_radius(self, frame_idx=None):
        if self.t is None:
            return None, self.scene.extent
        i = int(np.clip(self.slider.value() if frame_idx is None else frame_idx, 0, len(self.t) - 1))
        kind, idx = self.focus_combo.currentData() or ("system", -1)
        if kind == "sc":
            return np.asarray(self.sc[i], float)[:3], max(0.08 * self.scene.extent, 1e-4)
        if kind == "body" and 0 <= idx < len(getattr(self, "_body_meta", [])):
            bm = self._body_meta[idx]
            p = bm["pos"][i] if bm["moving"] else bm["pos"]
            r = bm["radius"] if bm["radius"] > 0 else 0.06 * self.scene.extent
            return np.asarray(p, float)[:3], max(r, 1e-5)
        return None, self.scene.extent

    def _on_focus_changed(self, *_):
        kind, _ = self.focus_combo.currentData() or ("system", -1)
        if kind == "system":
            self.follow_chk.setChecked(False)
            self.reset_camera()
        else:
            self._apply_camera_focus(zoom=False)

    def _apply_camera_focus(self, *, zoom: bool = False, frame_idx=None):
        p, r = self._target_pos_and_radius(frame_idx)
        if p is None:
            if zoom:
                self.reset_camera()
            return
        self.scene.opts["center"] = pg.Vector(float(p[0]), float(p[1]), float(p[2]))
        if zoom:
            self.scene.setCameraPosition(distance=max(5.5 * r, 0.08 * self.scene.extent))
        self.scene.update()

    def reset_camera(self):
        self.follow_chk.blockSignals(True)
        self.follow_chk.setChecked(False)
        self.follow_chk.blockSignals(False)
        self.focus_combo.blockSignals(True)
        self.focus_combo.setCurrentIndex(0)
        self.focus_combo.blockSignals(False)
        if getattr(self, "_default_fit", None) is not None:
            self.scene.fit(self._default_fit)
        else:
            ext = float(getattr(self, "_default_extent", self.scene.extent))
            self.scene.opts["center"] = pg.Vector(0, 0, 0)
            self.scene.setCameraPosition(distance=2.6 * ext, elevation=32, azimuth=-62)
        self.scene.update()

    def _frame_orbit(self, i):
        o, m = self.orbit, self.m
        X, t, N = o["X"], o["t"], self._n
        period = t[-1] - t[0]
        j = np.arange(i - int(0.3 * N), i + 1)
        if self._cycle == 0:
            j = j[j >= 0]
        tr = X[j % (N - 1) if N > 1 else j, :3]
        self._trail.setData(pos=tr if len(tr) > 1 else X[:2, :3])
        self._sc.setData(pos=X[i, :3][None])
        if self.ine._box.isVisible():
            j = np.arange(i - (N - 1), i + 1) + self._cycle * (N - 1)
            j = j[j >= 0]
            tj = t[0] + period * j / (N - 1)
            P = self._to_inertial(tj, X[j % (N - 1)] if len(j) else X[:1])
            if len(P) > 1:
                self._trail_i.setData(pos=P)
            self._sc_i.setData(pos=P[-1][None])
            self._turn_other(tj[-1])
        from ..constants import RADIUS
        days = (t[i] + self._cycle * period) * m.tstar / 86400.0
        rows = [f"t = {days:,.2f} d" + (f"   (period {self._cycle + 1})" if self._cycle else "")]
        for x, p, _, r in self._bodies():
            d = np.linalg.norm(X[i, :3] - [x, 0, 0]) * m.lstar
            rows.append(f"{p.title():9s} altitude {d - RADIUS.get(p, 0.0):13,.0f} km")
        rows.append(f"speed (rotating)  {np.linalg.norm(X[i, 3:6]) * m.vstar:8.3f} km/s")
        self.overlay.setText("\n".join(rows))
        self.overlay.show()
        self.when.setText(f"{days:,.1f} d of {period * m.tstar / 86400.0:,.1f} d")
        self._cur_sc_pos = X[i, :3].copy()
        if getattr(self, "follow_chk", None) is not None and self.follow_chk.isChecked():
            self._apply_focus(zoom=False)

    def _apply_focus(self, *, zoom: bool = False):
        if self.m is None:
            return
        idx = self.focus_combo.currentIndex()
        span = float(getattr(self, "_default_span", 0.5))
        if idx == 0:
            if zoom:
                self._reset_view()
            return
        if idx == 1:
            p = getattr(self, "_cur_sc_pos", None)
            if p is None and self.orbit is not None:
                p = self.orbit["X"][0, :3]
            if p is None:
                return
            self.rot.opts["center"] = pg.Vector(float(p[0]), float(p[1]), float(p[2]))
            if zoom:
                self.rot.setCameraPosition(distance=max(0.28 * span, 0.02))
        elif idx == 2:
            self.rot.opts["center"] = pg.Vector(-float(self.m.mu), 0.0, 0.0)
            if zoom:
                self.rot.setCameraPosition(distance=max(0.35 * span, 0.04))
        elif idx == 3:
            self.rot.opts["center"] = pg.Vector(1.0 - float(self.m.mu), 0.0, 0.0)
            if zoom:
                self.rot.setCameraPosition(distance=max(0.35 * span, 0.03))
        self.rot.update()

    def _reset_view(self):
        self.follow_chk.blockSignals(True)
        self.follow_chk.setChecked(False)
        self.follow_chk.blockSignals(False)
        self.focus_combo.blockSignals(True)
        self.focus_combo.setCurrentIndex(0)
        self.focus_combo.blockSignals(False)
        cen = getattr(self, "_default_cen", np.zeros(3))
        span = float(getattr(self, "_default_span", 1.0))
        planar = bool(getattr(self, "_default_planar", False))
        self.rot.opts["center"] = pg.Vector(*cen)
        self.rot.setCameraPosition(distance=2.5 * span * self.rot.wide(planar), elevation=90 if planar else 28, azimuth=-90)
        self.rot.update()

    def export_movie(self):
        if not self._n:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Orbit Animation", "halo_orbit.gif", "Animated GIF (*.gif);;MP4 Video (*.mp4)"
        )
        if not path:
            return
        was = self.timer.isActive()
        self.stop()
        n_out = min(100, self._n)
        idxs = np.linspace(0, self._n - 1, n_out).astype(int)
        export_animation(self.split, lambda k: self.set_frame(int(idxs[k])), n_out, path, fps=20)
        if was:
            self.start()

    def _turn_other(self, t):
        if self._other is None:
            return
        dot, side, lab = self._other
        p = np.array([side * np.cos(t), side * np.sin(t), 0.0])
        dot.setData(pos=p[None])
        lab.setData(pos=p + [0, 0, 0.03])

    def _frame_family(self, i):
        f = self.family[i]
        X = np.asarray(f["X"])
        self._line.setData(pos=X[:, :3], color=rgba(f.get("rgb") or stability_color(f["nu"])))
        if self.ine._box.isVisible():
            self._trail_i.setData(pos=self._to_inertial(np.asarray(f["T"]), X), color=rgba(f.get("rgb") or stability_color(f["nu"])))
            self._turn_other(0.0)
        self.overlay.setText(f"member {i + 1} of {self._n}\n{f['text']}")
        self.overlay.show()
        self.when.setText(f"member {i + 1} / {self._n}")
        self.memberShown.emit(i)

    def _frame_flow(self, i):
        for it, P in self._clouds:
            it.setData(pos=P[:, min(i, P.shape[1] - 1)])
        d = self.flow["days"] * i / max(self._n - 1, 1)
        self.overlay.setText(f"{d:,.1f} d along the manifolds\n(stable: towards the orbit; unstable: away from it)")
        self.overlay.show()
        self.when.setText(f"{d:,.1f} d")

    # ---- clock
    def _slid(self, i):
        self._pos, self._cycle = float(i), 0
        self.set_frame(i)

    def toggle(self):
        self.stop() if self.timer.isActive() else self.start()

    def start(self):
        if not self._n:
            return
        if self._pos >= self._n - 1:
            self._pos = 0.0
        self.timer.start()
        self.play.setText("❚❚")

    def stop(self):
        self.timer.stop()
        self.play.setText("▶")

    def _tick(self):
        if not self._n or self._dirty:
            return
        dur = float(self.speed.currentData() or 12.0)
        k = self.mode.currentIndex()
        if k == 1:                                         # family: there and back
            self._dir = getattr(self, "_dir", 1)
            self._pos += self._dir * self._n * self.timer.interval() / 1000.0 / dur
            if self._pos >= self._n - 1 or self._pos <= 0:
                self._pos = float(np.clip(self._pos, 0, self._n - 1))
                self._dir = -1 if self._pos > 0 else 1
        else:
            self._pos += self._n * self.timer.interval() / 1000.0 / dur
            if self._pos >= self._n - 1:
                if k == 0 and not self.loop.isChecked():
                    self._pos = float(self._n - 1)
                    self.stop()
                else:
                    self._pos = 0.0
                    self._cycle += k == 0
        self.set_frame(int(self._pos))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place()

    def two_views(self):
        return not (self.rot._box.isHidden() or self.ine._box.isHidden())

    def main_view(self):
        return self.ine if self.rot._box.isHidden() else self.rot

    def _place_notice(self):
        self._notice.adjustSize()
        le, _, ri, _ = self.main_view().insets
        self._notice.move(max(int(le + (self.width() - le - ri - self._notice.width()) / 2), 8), int(0.42 * self.height()))
        self._notice.raise_()

    def _place(self):
        one = not self.two_views()
        if not self._notice.isHidden():
            self._place_notice()
        for s in (self.rot, self.ine):
            s._title.setVisible(not one)
        le, _, ri, _ = self.main_view().insets if one else (0, 0, 0, 0)
        low = self.time_bar.place(le, ri, self.width(), self.height())
        for s in (self.rot, self.ine):
            s.set_insets(bottom=low, **({} if one else dict(left=0, right=0)))
        self.overlay.adjustSize()
        self.overlay.move(
            max(10, self.rot.width() - self.overlay.width() - 10),
            max(10, self.rot.height() - self.overlay.height() - 46 - low),       # above the view buttons
        )

    def hideEvent(self, e):
        self._was = self.timer.isActive()
        self.stop()
        super().hideEvent(e)


def export_animation(widget: QtWidgets.QWidget, step_fn, n_frames: int, out_path, fps: int = 20):
    """Capture ``n_frames`` snapshots of ``widget`` after calling ``step_fn(i)``.

    Supports ``.gif`` (via Pillow when installed), ``.mp4`` (via ``ffmpeg`` on
    PATH), or otherwise writes a numbered PNG sequence directory.
    """
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    out = Path(out_path)
    ext = out.suffix.lower()
    imgs = []
    app = QtWidgets.QApplication.instance()
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for i in range(max(1, int(n_frames))):
            step_fn(i)
            if app is not None:
                app.processEvents()
            pm = widget.grab()
            fp = tdir / f"frame_{i:05d}.png"
            pm.save(str(fp), "PNG")
            imgs.append(fp)
        if ext == ".gif":
            try:
                from PIL import Image
                pil = [Image.open(fp) for fp in imgs]
                pil[0].save(out, save_all=True, append_images=pil[1:], duration=max(10, int(1000 / fps)), loop=0)
                return out
            except ImportError:
                pass
        if ext == ".mp4" and shutil.which("ffmpeg"):
            subprocess.run(
                ["ffmpeg", "-y", "-framerate", str(fps), "-i", str(tdir / "frame_%05d.png"),
                 "-pix_fmt", "yuv420p", str(out)],
                check=True, capture_output=True,
            )
            return out
        # Fallback: copy PNG sequence
        seq_dir = out.with_suffix("") if ext else out
        seq_dir.mkdir(parents=True, exist_ok=True)
        for fp in imgs:
            shutil.copy2(fp, seq_dir / fp.name)
        return seq_dir
