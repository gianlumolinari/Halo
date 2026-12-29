"""3D models of spacecraft: NASA 3D Resources meshes (nasa_meshes.py) and simple
models drawn from basic shapes where NASA has none."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL

from .planets import _pop_item_matrices, _push_item_matrices
from .rockets import _draw_box, _draw_frustum


def _draw_parabolic_dish(z_apex: float, r_max: float, depth: float, color,
                         n_rings: int = 8, n_seg: int = 28, ox: float = 0.0, oy: float = 0.0,
                         axis: str = "z"):
    """Draw a smooth parabolic high-gain antenna dish with central feed horn."""
    GL.glPushMatrix()
    GL.glTranslatef(float(ox), float(oy), float(z_apex))
    if axis == "x":
        GL.glRotatef(90.0, 0.0, 1.0, 0.0)
    elif axis == "-x":
        GL.glRotatef(-90.0, 0.0, 1.0, 0.0)
    elif axis == "y":
        GL.glRotatef(-90.0, 1.0, 0.0, 0.0)
    elif axis == "-y":
        GL.glRotatef(90.0, 1.0, 0.0, 0.0)
    elif axis == "-z":
        GL.glRotatef(180.0, 1.0, 0.0, 0.0)

    ts = np.linspace(0.0, 1.0, n_rings + 1)
    rs = r_max * ts
    zs = depth * (ts ** 2)
    for i in range(n_rings):
        _draw_frustum(float(zs[i]), float(zs[i + 1]), float(rs[i]), float(rs[i + 1]), color, n_seg=n_seg)
    _draw_frustum(0.0, depth * 2.1, r_max * 0.04, r_max * 0.06, (0.25, 0.28, 0.34), n_seg=12)
    _draw_frustum(depth * 2.0, depth * 2.35, r_max * 0.14, r_max * 0.09, (0.82, 0.68, 0.25), n_seg=14, cap_top=True)
    GL.glPopMatrix()


def _draw_hex_prism(cx: float, cy: float, z0: float, z1: float, radius: float, color):
    ang = np.linspace(0.0, 2.0 * math.pi, 7)
    xs = cx + radius * np.cos(ang)
    ys = cy + radius * np.sin(ang)
    GL.glColor4f(color[0], color[1], color[2], 1.0)
    GL.glBegin(GL.GL_TRIANGLE_FAN)
    GL.glNormal3f(0, 0, 1)
    GL.glVertex3f(cx, cy, z1)
    for x, y in zip(xs, ys):
        GL.glVertex3f(float(x), float(y), float(z1))
    GL.glEnd()
    GL.glBegin(GL.GL_TRIANGLE_FAN)
    GL.glNormal3f(0, 0, -1)
    GL.glVertex3f(cx, cy, z0)
    for x, y in zip(xs[::-1], ys[::-1]):
        GL.glVertex3f(float(x), float(y), float(z0))
    GL.glEnd()
    GL.glBegin(GL.GL_QUAD_STRIP)
    for i in range(7):
        a = ang[i]
        GL.glNormal3f(math.cos(a), math.sin(a), 0.0)
        GL.glVertex3f(float(xs[i]), float(ys[i]), float(z0))
        GL.glVertex3f(float(xs[i]), float(ys[i]), float(z1))
    GL.glEnd()


_SC_TEX_CACHE: dict[tuple[int, str], int] = {}


def _get_sc_texture(kind: str) -> int:
    """Procedural aerospace material textures: photovoltaic solar cells, crinkled Gold MLI, Kapton foil."""
    try:
        from PIL import Image, ImageDraw
        from PySide6 import QtGui
        ctx = QtGui.QOpenGLContext.currentContext()
        ck = id(ctx) if ctx is not None else 0
    except Exception:
        return 0
    key = (ck, kind)
    if key in _SC_TEX_CACHE:
        return _SC_TEX_CACHE[key]
    W, H = 256, 256
    if kind == "solar":
        im = Image.new("RGB", (W, H), (14, 34, 88))
        d = ImageDraw.Draw(im)
        for r in range(8):
            for c in range(4):
                x0, y0 = c * 64 + 3, r * 32 + 2
                x1, y1 = (c + 1) * 64 - 3, (r + 1) * 32 - 2
                shade = 16 + ((r * 7 + c * 13) % 12)
                d.rectangle([x0, y0, x1, y1], fill=(shade, shade + 24, shade + 78), outline=(145, 168, 205), width=1)
                for fy in range(y0 + 6, y1, 6):
                    d.line([(x0 + 2, fy), (x1 - 2, fy)], fill=(60, 92, 152), width=1)
                d.polygon([(x0, y0), (x0 + 5, y0), (x0, y0 + 5)], fill=(190, 202, 222))
                d.polygon([(x1, y1), (x1 - 5, y1), (x1, y1 - 5)], fill=(190, 202, 222))
    elif kind == "mli_gold":
        rng = np.random.default_rng(42)
        yy, xx = np.mgrid[0:H, 0:W]
        crinkle = (
            np.sin(xx * 0.19 + np.sin(yy * 0.13) * 2.4) * 0.35
            + np.cos(yy * 0.23 - np.cos(xx * 0.17) * 2.1) * 0.35
            + np.sin((xx + yy) * 0.11) * 0.25
            + rng.normal(0.0, 0.08, (H, W))
        )
        crinkle = np.clip(0.5 + 0.36 * crinkle, 0.0, 1.0)
        r = np.clip((178 + 75 * crinkle), 0, 255).astype(np.uint8)
        g = np.clip((122 + 86 * crinkle), 0, 255).astype(np.uint8)
        b = np.clip((26 + 44 * crinkle), 0, 255).astype(np.uint8)
        im = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
        d = ImageDraw.Draw(im)
        for p in range(0, W, 64):
            d.line([(p, 0), (p, H)], fill=(120, 82, 20), width=2)
            d.line([(0, p), (W, p)], fill=(120, 82, 20), width=2)
    elif kind == "mli_black":
        # Conductive black carbon-Kapton MLI (JUICE, Hera upper deck, Gaia payload tent, Euclid)
        rng = np.random.default_rng(77)
        yy, xx = np.mgrid[0:H, 0:W]
        crinkle = (
            np.sin(xx * 0.17 + np.sin(yy * 0.14) * 2.2) * 0.35
            + np.cos(yy * 0.21 - np.cos(xx * 0.16) * 2.0) * 0.35
            + rng.normal(0.0, 0.06, (H, W))
        )
        crinkle = np.clip(0.5 + 0.38 * crinkle, 0.0, 1.0)
        r = np.clip(22 + 34 * crinkle, 0, 255).astype(np.uint8)
        g = np.clip(25 + 36 * crinkle, 0, 255).astype(np.uint8)
        b = np.clip(32 + 44 * crinkle, 0, 255).astype(np.uint8)
        im = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
        d = ImageDraw.Draw(im)
        for p in range(0, W, 64):
            d.line([(p, 0), (p, H)], fill=(12, 14, 18), width=2)
            d.line([(0, p), (W, p)], fill=(12, 14, 18), width=2)
    elif kind == "osr_radiator":
        # Glossy Optical Solar Reflector (OSR) thermal radiator tile mosaic
        im = Image.new("RGB", (W, H), (218, 226, 238))
        d = ImageDraw.Draw(im)
        for r in range(8):
            for c in range(8):
                x0, y0 = c * 32 + 2, r * 32 + 2
                x1, y1 = (c + 1) * 32 - 2, (r + 1) * 32 - 2
                sh = 212 + ((r * 5 + c * 9) % 24)
                d.rectangle([x0, y0, x1, y1], fill=(sh, sh + 5, min(255, sh + 12)), outline=(130, 145, 168), width=1)
    else:
        rng = np.random.default_rng(99)
        yy, xx = np.mgrid[0:H, 0:W]
        ripple = 0.5 + 0.28 * np.sin(xx * 0.14 + np.cos(yy * 0.11) * 1.8) + 0.16 * np.cos(yy * 0.18) + rng.normal(0.0, 0.04, (H, W))
        ripple = np.clip(ripple, 0.0, 1.0)
        r = np.clip(175 + 62 * ripple, 0, 255).astype(np.uint8)
        g = np.clip(182 + 60 * ripple, 0, 255).astype(np.uint8)
        b = np.clip(192 + 56 * ripple, 0, 255).astype(np.uint8)
        im = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")

    raw = im.convert("RGBA").tobytes()
    tid = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, W, H, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, raw)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    _SC_TEX_CACHE[key] = tid
    return tid


def _draw_textured_box(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float,
                       tex_kind: str, tint=(1.0, 1.0, 1.0), uv_rep: float = 1.0):
    tid = _get_sc_texture(tex_kind)
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    x0, x1, y0, y1, z0, z1 = cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz
    if tid:
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glColor4f(tint[0], tint[1], tint[2], 1.0)
    u = float(uv_rep)
    faces = [
        ((0, 0, 1), [(x0, y0, z1, 0, 0), (x1, y0, z1, u, 0), (x1, y1, z1, u, u), (x0, y1, z1, 0, u)]),
        ((0, 0, -1), [(x0, y1, z0, 0, 0), (x1, y1, z0, u, 0), (x1, y0, z0, u, u), (x0, y0, z0, 0, u)]),
        ((1, 0, 0), [(x1, y0, z0, 0, 0), (x1, y1, z0, u, 0), (x1, y1, z1, u, u), (x1, y0, z1, 0, u)]),
        ((-1, 0, 0), [(x0, y1, z0, 0, 0), (x0, y0, z0, u, 0), (x0, y0, z1, u, u), (x0, y1, z1, 0, u)]),
        ((0, 1, 0), [(x1, y1, z0, 0, 0), (x0, y1, z0, u, 0), (x0, y1, z1, u, u), (x1, y1, z1, 0, u)]),
        ((0, -1, 0), [(x0, y0, z0, 0, 0), (x1, y0, z0, u, 0), (x1, y0, z1, u, u), (x0, y0, z1, 0, u)]),
    ]
    GL.glBegin(GL.GL_QUADS)
    for n, vs in faces:
        GL.glNormal3f(*n)
        for vx, vy, vz, s, t in vs:
            GL.glTexCoord2f(s, t)
            GL.glVertex3f(vx, vy, vz)
    GL.glEnd()
    if tid:
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDisable(GL.GL_TEXTURE_2D)


def _draw_textured_cylinder(z0: float, z1: float, r0: float, r1: float, tex_kind: str,
                            n_seg: int = 32, uv_u: float = 3.0, uv_v: float = 1.5, tint=(1.0, 1.0, 1.0)):
    tid = _get_sc_texture(tex_kind)
    if tid:
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glColor4f(tint[0], tint[1], tint[2], 1.0)
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    GL.glBegin(GL.GL_QUAD_STRIP)
    for i, a in enumerate(ang):
        ca, sa = math.cos(a), math.sin(a)
        u = uv_u * (i / float(n_seg))
        GL.glNormal3f(ca, sa, 0.0)
        GL.glTexCoord2f(u, 0.0); GL.glVertex3f(r0 * ca, r0 * sa, z0)
        GL.glTexCoord2f(u, uv_v); GL.glVertex3f(r1 * ca, r1 * sa, z1)
    GL.glEnd()
    if tid:
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glDisable(GL.GL_TEXTURE_2D)


def _draw_tube(p0, p1, radius: float, color=(0.14, 0.16, 0.20), n_seg: int = 12):
    a = np.asarray(p0, float)
    b = np.asarray(p1, float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return
    u = d / L
    GL.glPushMatrix()
    GL.glTranslatef(float(a[0]), float(a[1]), float(a[2]))
    cz = float(np.clip(u[2], -1.0, 1.0))
    ang = math.degrees(math.acos(cz))
    ax, ay = -float(u[1]), float(u[0])
    if math.hypot(ax, ay) > 1e-7:
        GL.glRotatef(ang, ax, ay, 0.0)
    elif cz < 0.0:
        GL.glRotatef(180.0, 1.0, 0.0, 0.0)
    _draw_frustum(0.0, L, radius, radius, color, n_seg=n_seg, cap_bottom=True, cap_top=True)
    GL.glPopMatrix()


def _draw_solar_wing(x0: float, x1: float, cy: float, cz: float, width_y: float,
                     n_panels: int = 3, cell_col=(0.10, 0.26, 0.62)):
    frame_col = (0.76, 0.80, 0.86)
    gold_hinge = (0.86, 0.70, 0.26)
    L = x1 - x0
    sgn = 1.0 if L >= 0 else -1.0
    seg_l = abs(L) / max(1, n_panels)
    _draw_frustum(cz - 0.08, cz + 0.08, 0.09, 0.09, (0.45, 0.48, 0.54), n_seg=14, ox=x0 - sgn * 0.08, oy=cy)
    _draw_tube((x0 - sgn * 0.14, cy, cz), (x0 + sgn * 0.18, cy + 0.34 * width_y, cz), 0.036, frame_col, 10)
    _draw_tube((x0 - sgn * 0.14, cy, cz), (x0 + sgn * 0.18, cy - 0.34 * width_y, cz), 0.036, frame_col, 10)
    _draw_tube((x0 + sgn * 0.18, cy - 0.34 * width_y, cz), (x0 + sgn * 0.18, cy + 0.34 * width_y, cz), 0.028, frame_col, 8)
    for k in range(n_panels):
        px = x0 + sgn * (k + 0.5) * seg_l
        thick = max(0.032, width_y * 0.032)
        _draw_box(px, cy, cz, seg_l * 0.94, width_y, thick, frame_col)
        _draw_textured_box(px, cy, cz + thick * 0.56, seg_l * 0.89, width_y * 0.91, 0.014, "solar", (1.0, 1.0, 1.0), uv_rep=1.0)
        _draw_textured_box(px, cy, cz - thick * 0.56, seg_l * 0.89, width_y * 0.91, 0.012, "mli_gold", (0.72, 0.64, 0.44), uv_rep=1.0)
        if k < n_panels - 1:
            hx = x0 + sgn * (k + 1.0) * seg_l
            for sy in (-0.36, 0.36):
                _draw_box(hx, cy + sy * width_y, cz, seg_l * 0.09, 0.075, 0.075, gold_hinge)


class GLSpacecraftModelItem(gl.GLGraphicsItem.GLGraphicsItem):
    """High-detail 3D OpenGL spacecraft / CubeSat renderer (NASA UV-textured CAD + aerospace models)."""

    def __init__(self, key: str = "jwst", *, scale: float = 1.0, spin_deg: float = 0.0,
                 dcm: Optional[np.ndarray] = None, pos=(0.0, 0.0, 0.0), parentItem=None):
        super().__init__(parentItem=parentItem)
        self.key = str(key).lower()
        self.scale = float(scale)
        self.spin_deg = float(spin_deg)
        self.dcm = None if dcm is None else np.asarray(dcm, float).reshape(3, 3)
        self.pos = np.asarray(pos, float)[:3]

    def set_pose(self, *, pos=None, dcm=None, spin_deg: Optional[float] = None):
        if pos is not None:
            self.pos = np.asarray(pos, float)[:3]
        if dcm is not None:
            self.dcm = np.asarray(dcm, float).reshape(3, 3)
        if spin_deg is not None:
            self.spin_deg = float(spin_deg)
        self.update()

    def paint(self):
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        pushed = _push_item_matrices(self)
        try:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glEnable(GL.GL_NORMALIZE)
            GL.glShadeModel(GL.GL_SMOOTH)
            GL.glEnable(GL.GL_LIGHTING)
            GL.glEnable(GL.GL_LIGHT0)
            GL.glEnable(GL.GL_LIGHT1)
            GL.glEnable(GL.GL_LIGHT2)
            GL.glEnable(GL.GL_COLOR_MATERIAL)
            GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)

            # Balanced three-point studio illumination (prevents white blowout while keeping crisp 3D depth)
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [0.85, -0.75, 0.85, 0.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [0.78, 0.76, 0.72, 1.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPECULAR, [0.55, 0.55, 0.60, 1.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, [0.18, 0.20, 0.24, 1.0])

            GL.glLightfv(GL.GL_LIGHT1, GL.GL_POSITION, [-0.85, 0.70, -0.35, 0.0])
            GL.glLightfv(GL.GL_LIGHT1, GL.GL_DIFFUSE, [0.24, 0.30, 0.42, 1.0])
            GL.glLightfv(GL.GL_LIGHT1, GL.GL_AMBIENT, [0.05, 0.06, 0.10, 1.0])

            GL.glLightfv(GL.GL_LIGHT2, GL.GL_POSITION, [0.10, 0.95, 0.55, 0.0])
            GL.glLightfv(GL.GL_LIGHT2, GL.GL_DIFFUSE, [0.16, 0.18, 0.22, 1.0])

            GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, [0.55, 0.55, 0.62, 1.0])
            GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 58.0)

            lighting = getattr(self, "lighting", 0)
            if lighting:
                # Preserve UV textures and material response. Use a neutral key
                # and a cool back light with much less fill for the sunlit view.
                GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, [0.035,0.04,0.055,1.])
                GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [1.,-0.35,0.42 if lighting==1 else -0.9,0.])
                GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [1.,0.96,0.89,1.])
                GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, [0.045,0.05,0.065,1.])
                GL.glLightfv(GL.GL_LIGHT1, GL.GL_DIFFUSE, [0.09,0.12,0.18,1.])
                GL.glLightfv(GL.GL_LIGHT2, GL.GL_POSITION, [-0.5,0.8,-0.7,0.])
                GL.glLightfv(GL.GL_LIGHT2, GL.GL_DIFFUSE, [0.28,0.46,0.72,1.] if lighting==2 else [0.04,0.05,0.07,1.])
            GL.glPushMatrix()
            GL.glTranslatef(float(self.pos[0]), float(self.pos[1]), float(self.pos[2]))
            if self.dcm is not None:
                M = np.eye(4, dtype=np.float32)
                M[:3, :3] = self.dcm.T
                GL.glMultMatrixf(M.T.ravel())
            if self.spin_deg != 0.0:
                GL.glRotatef(self.spin_deg, 0.0, 0.0, 1.0)
            GL.glScalef(self.scale, self.scale, self.scale)
            self._paint_craft()
            GL.glPopMatrix()
        finally:
            _pop_item_matrices(pushed)
            GL.glPopAttrib()

    def _paint_craft(self):
        k = self.key
        from .nasa_meshes import draw_nasa_mesh, esa_mesh, has_nasa_mesh
        if has_nasa_mesh(k):
            sc_map = {
                "cubesat_1u": 1.65,
                "cubesat_3u": 2.45,
                "jwst": 4.40,
                "voyager": 4.55,
                "hubble": 4.10,
                "roman": 4.10,
                "rosetta": 4.85,
                "cassini": 4.25,
                "parker": 3.95,
                "iss": 4.90,
                "juno": 4.60,
                "osiris": 4.25,
                "lro": 4.15,
                "tess": 3.95,
                "mro": 4.45,
                "cubesat_6u": 3.85,
                "gateway": 4.35,
                "galileo": 4.25,
                "dawn": 4.55,
                "messenger": 4.10,
            }
            if draw_nasa_mesh(k, scale=ESA_VIEW[k][0] if esa_mesh(k) else sc_map.get(k, 4.1)):
                return

        GOLD = (0.86, 0.68, 0.22)
        SILVER = (0.78, 0.81, 0.86)
        WHITE = (0.94, 0.95, 0.97)
        DARK = (0.14, 0.16, 0.20)
        CARBON = (0.09, 0.10, 0.13)
        BLUE = (0.10, 0.28, 0.68)

        if k == "cubesat_6u":
            _draw_textured_box(0, 0, 0, 0.68, 1.34, 2.15, "mli_gold", (1.0, 1.0, 1.0), uv_rep=1.2)
            for sx in (-0.34, 0.34):
                for sy in (-0.67, 0.67):
                    _draw_box(sx, sy, 0, 0.075, 0.075, 2.24, SILVER)
            _draw_textured_box(0, 0, 1.10, 0.56, 1.18, 0.06, "silver_foil", (0.95, 0.96, 1.0), uv_rep=1.0)
            _draw_solar_wing(0.40, 2.95, 0.0, 0.0, 1.20, n_panels=3, cell_col=BLUE)
            _draw_solar_wing(-0.40, -2.95, 0.0, 0.0, 1.20, n_panels=3, cell_col=BLUE)
            _draw_frustum(0.0, 0.38, 0.14, 0.22, DARK, n_seg=16, ox=0.20, oy=0.56)
            _draw_frustum(-1.35, -1.07, 0.18, 0.08, DARK, n_seg=16)

        elif k == "cubesat_12u":
            _draw_textured_box(0, 0, 0, 1.28, 1.28, 2.10, "mli_gold", (1.0, 1.0, 1.0), uv_rep=1.2)
            for sx in (-0.64, 0.64):
                for sy in (-0.64, 0.64):
                    _draw_box(sx, sy, 0, 0.085, 0.085, 2.20, SILVER)
            _draw_solar_wing(0.70, 3.75, 0.0, 0.0, 1.22, n_panels=4, cell_col=BLUE)
            _draw_solar_wing(-0.70, -3.75, 0.0, 0.0, 1.22, n_panels=4, cell_col=BLUE)
            _draw_parabolic_dish(1.12, 0.88, 0.19, WHITE, n_rings=8, n_seg=28)
            _draw_frustum(-1.34, -1.04, 0.30, 0.18, (0.28, 0.55, 0.92), n_seg=18)

        elif k == "hera":
            # Museum-grade ESA Hera: quilted gold Kapton lower bus + conductive black carbon MLI upper asteroid deck,
            # OSR radiator louvers, 1.13 m side/top parabolic HGA + tripod + sub-reflector, 11.5 m twin GaAs wings,
            # dual AFC optical baffles, TIRI/PALT/HyperScout-H, Milani & Juventas 6U deployers, star trackers & RCS pods!
            _draw_textured_box(0, 0, -0.22, 1.68, 1.68, 1.38, "mli_gold", (1.0, 0.96, 0.85), uv_rep=1.6)
            _draw_textured_box(0, 0, 0.64, 1.72, 1.72, 0.44, "mli_black", (1.0, 1.0, 1.0), uv_rep=1.4)
            # Corner titanium edge frames + glossy white OSR thermal radiator panels on +Y and -X
            for sx in (-0.85, 0.85):
                for sy in (-0.85, 0.85):
                    _draw_box(sx, sy, 0.0, 0.085, 0.085, 1.92, SILVER)
            _draw_textured_box(0.0, 0.88, -0.18, 1.28, 0.06, 1.04, "osr_radiator", (1.0, 1.0, 1.0), uv_rep=1.5)
            # 11.5 m twin 3-panel GaAs solar wings (with articulated yokes + gold rear thermal backing)
            _draw_solar_wing(0.95, 5.75, 0.0, 0.08, 1.48, n_panels=3, cell_col=BLUE)
            _draw_solar_wing(-0.95, -5.75, 0.0, 0.08, 1.48, n_panels=3, cell_col=BLUE)
            # 1.13 m parabolic white X-band HGA dish + tripod struts + gold coaxial sub-reflector
            _draw_parabolic_dish(0.88, 0.78, 0.22, WHITE, n_rings=12, n_seg=40, oy=0.26)
            for a in (0.0, 2.094, 4.189):
                _draw_tube((0.60 * math.cos(a), 0.26 + 0.60 * math.sin(a), 1.05), (0.0, 0.26, 1.58), 0.026, SILVER, 8)
            _draw_frustum(1.50, 1.66, 0.11, 0.07, GOLD, n_seg=16, oy=0.26, cap_top=True)
            # Asteroid optical payload deck: dual AFC cameras, TIRI thermal camera, PALT laser altimeter, HyperScout-H
            for ox in (-0.48, 0.48):
                _draw_frustum(0.86, 1.32, 0.17, 0.14, SILVER, n_seg=18, ox=ox, oy=-0.46)
                _draw_frustum(1.28, 1.38, 0.14, 0.17, CARBON, n_seg=18, ox=ox, oy=-0.46)  # stray-light optical baffle
            _draw_frustum(0.86, 1.24, 0.21, 0.19, DARK, n_seg=20, ox=0.0, oy=-0.56)
            _draw_box(0.54, 0.56, 0.96, 0.26, 0.22, 0.22, (0.28, 0.32, 0.40))
            # Milani & Juventas 6U CubeSat spring deployers on -Y face with visible gold/blue stowed panels
            for cz, accent in ((0.28, GOLD), (-0.32, (0.20, 0.50, 0.86))):
                _draw_textured_box(0.0, -1.04, cz, 0.78, 0.42, 0.46, "silver_foil", (0.90, 0.94, 0.98), uv_rep=1.0)
                _draw_box(0.0, -1.26, cz, 0.66, 0.04, 0.36, accent)
            # Dual canted star tracker baffles + S-band LGA mast
            _draw_tube((0.72, 0.72, 0.85), (1.05, 1.05, 1.22), 0.06, DARK, 12)
            _draw_tube((-0.72, 0.72, 0.85), (-1.05, 1.05, 1.22), 0.06, DARK, 12)
            # Aft hydrazine main thruster bell + launcher adapter ring + 4 corner RCS clusters
            _draw_frustum(-1.05, -0.90, 0.58, 0.62, SILVER, n_seg=28)
            _draw_frustum(-1.42, -0.98, 0.34, 0.15, DARK, n_seg=24)
            for sx in (-0.66, 0.66):
                for sy in (-0.66, 0.66):
                    _draw_frustum(-1.14, -0.92, 0.08, 0.04, SILVER, n_seg=10, ox=sx, oy=sy)

        elif k == "juice":
            # Museum-grade ESA JUICE: quilted black conductive MLI bus + OSR thermal radiators + gold thruster skirt,
            # 2.5 m fixed white parabolic HGA dish (+Y sun-shield/Earth face) + steerable MGA,
            # iconic 85 m^2 CROSS-SHAPED 10-panel GaAs solar wings, 16 m RIME radar dipole, 10.6 m J-MAG lattice boom,
            # 4× RPWI Langmuir probe booms with spherical sensors & 425 N main engine!
            _draw_textured_box(0.0, 0.0, 0.08, 1.62, 1.72, 1.88, "mli_black", (1.0, 1.0, 1.0), uv_rep=1.8)
            _draw_textured_box(0.0, 0.0, -0.82, 1.65, 1.75, 0.46, "mli_gold", (0.98, 0.92, 0.78), uv_rep=1.5)
            # Glossy white OSR radiator panels on -Y and +X/-X faces
            _draw_textured_box(0.0, -0.89, 0.15, 1.26, 0.05, 1.15, "osr_radiator", (1.0, 1.0, 1.0), uv_rep=1.6)
            for sx in (-0.82, 0.82):
                for sy in (-0.87, 0.87):
                    _draw_box(sx, sy, 0.0, 0.075, 0.075, 2.15, SILVER)
            # 2.5 m fixed white parabolic HGA dish on +Z face with tripod feed horn & gold sub-reflector
            _draw_parabolic_dish(1.06, 1.24, 0.32, WHITE, n_rings=12, n_seg=40)
            for a in (0.0, 2.094, 4.189):
                _draw_tube((0.92 * math.cos(a), 0.92 * math.sin(a), 1.28), (0.0, 0.0, 1.98), 0.030, SILVER, 8)
            _draw_frustum(1.90, 2.08, 0.15, 0.095, GOLD, n_seg=18, cap_top=True)
            # Steerable Medium Gain Antenna (MGA) on +Y side
            _draw_parabolic_dish(0.35, 0.34, 0.10, WHITE, axis="y", oy=1.10)
            # Iconic CROSS-SHAPED 10-panel GaAs solar wings (+X and -X)!
            _draw_solar_wing(0.90, 5.75, 0.0, 0.0, 1.40, n_panels=3, cell_col=BLUE)
            _draw_solar_wing(-0.90, -5.75, 0.0, 0.0, 1.40, n_panels=3, cell_col=BLUE)
            for sgn_x in (-1.0, 1.0):
                cx_cross = sgn_x * 2.52
                for sgn_y in (-1.0, 1.0):
                    py = sgn_y * 1.48
                    _draw_box(cx_cross, py, 0.0, 1.46, 1.50, 0.048, SILVER)
                    _draw_textured_box(cx_cross, py, 0.034, 1.36, 1.40, 0.015, "solar", (1.0, 1.0, 1.0), uv_rep=1.0)
                    _draw_textured_box(cx_cross, py, -0.034, 1.36, 1.40, 0.012, "mli_gold", (0.72, 0.64, 0.44), uv_rep=1.0)
            # 16 m RIME subsurface ice-penetrating radar dipole antenna (distinctive gold-amber tubular booms)
            _draw_tube((0.0, -4.85, -0.58), (0.0, 4.85, -0.58), 0.042, (0.90, 0.74, 0.30), 12)
            # 10.6 m J-MAG Magnetometer boom with mid & tip fluxgate sensors
            _draw_tube((0.0, -0.85, -0.25), (0.0, -4.45, -2.25), 0.038, SILVER, 10)
            _draw_box(0.0, -2.95, -1.42, 0.18, 0.18, 0.18, GOLD)
            _draw_box(0.0, -4.45, -2.25, 0.25, 0.25, 0.25, GOLD)
            # 4× RPWI Langmuir Probe stacer booms with spherical plasma sensors!
            for sx in (-1.0, 1.0):
                for sz in (-0.65, 0.55):
                    p_tip = (sx * 1.95, -1.65, sz * 1.55)
                    _draw_tube((sx * 0.75, -0.80, sz * 0.5), p_tip, 0.018, SILVER, 8)
                    _draw_frustum(p_tip[2] - 0.08, p_tip[2] + 0.08, 0.08, 0.08, GOLD, n_seg=12, ox=p_tip[0], oy=p_tip[1], cap_top=True, cap_bottom=True)
            # Optical remote-sensing deck (JANUS, MAJIS, GALA, UVS) & 425 N main engine nozzle
            _draw_frustum(0.05, 0.42, 0.22, 0.18, SILVER, n_seg=18, ox=0.42, oy=0.92)
            _draw_frustum(0.05, 0.36, 0.18, 0.16, DARK, n_seg=18, ox=-0.42, oy=0.92)
            _draw_frustum(-1.48, -1.04, 0.38, 0.16, DARK, n_seg=24)

        elif k == "euclid":
            # Museum-grade ESA Euclid: 12-sided quilted gold MLI Service Module + black conductive Korsch telescope
            # + flared optical baffle hood + iconic integrated 3-bay solar-array sunshield + K-band steerable HGA!
            _draw_textured_cylinder(-2.15, -0.55, 1.52, 1.58, "mli_gold", n_seg=12, uv_u=3.2, uv_v=1.3)
            _draw_frustum(-2.15, -2.14, 0.01, 1.52, GOLD, n_seg=12, cap_bottom=True)
            _draw_frustum(-0.56, -0.54, 1.58, 1.58, SILVER, n_seg=12, cap_top=True)
            _draw_textured_box(-1.52, 0.0, -1.35, 0.06, 1.35, 1.15, "osr_radiator", (1.0, 1.0, 1.0), uv_rep=1.4)
            _draw_frustum(-2.48, -2.15, 0.88, 1.05, DARK, n_seg=28)
            for a in (0.4, 2.0, 3.6, 5.2):
                _draw_frustum(-2.35, -2.15, 0.09, 0.04, SILVER, n_seg=10, ox=1.15 * math.cos(a), oy=1.15 * math.sin(a))
            # Carbon-fiber Payload Module (1.2 m SiC Korsch telescope with quilted black MLI + inner mirror glint + flared hood)
            _draw_textured_cylinder(-0.55, 2.05, 1.06, 1.06, "mli_black", n_seg=32, uv_u=3.0, uv_v=2.0)
            _draw_frustum(1.65, 2.42, 1.06, 1.26, CARBON, n_seg=32, cap_top=False)
            _draw_frustum(-0.40, -0.22, 0.92, 0.92, (0.78, 0.86, 0.96), n_seg=28, cap_top=True)
            # Iconic side integrated Sunshield + 3-bay GaAs solar array wall (+X side)
            _draw_textured_box(1.70, 0.0, 0.15, 0.09, 3.32, 4.42, "solar", (1.0, 1.0, 1.0), uv_rep=2.0)
            _draw_textured_box(1.58, 0.0, 0.15, 0.08, 3.44, 4.54, "silver_foil", (0.94, 0.96, 1.0), uv_rep=1.5)
            GL.glPushMatrix()
            GL.glTranslatef(1.42, 0.0, 2.52)
            GL.glRotatef(-24.0, 0.0, 1.0, 0.0)
            _draw_textured_box(0.0, 0.0, 0.0, 0.08, 3.26, 0.98, "silver_foil", (0.92, 0.95, 1.0), uv_rep=1.0)
            GL.glPopMatrix()
            for sy in (-1.08, 1.08):
                _draw_tube((1.02, sy * 0.65, -1.2), (1.55, sy, -1.2), 0.048, SILVER, 10)
                _draw_tube((0.95, sy * 0.55, 1.15), (1.55, sy, 1.15), 0.048, SILVER, 10)
            _draw_parabolic_dish(-1.35, 0.52, 0.15, WHITE, axis="-x", oy=-1.35)
            _draw_frustum(-1.35, -0.95, 0.12, 0.22, DARK, n_seg=14, ox=-1.35, oy=0.85)

        elif k == "ramses":
            # ESA RAMSES (Hera-heritage Apophis planetary defense spacecraft): quilted gold Kapton lower bus,
            # conductive black upper optical deck, OSR thermal radiator, twin 3-panel GaAs wings,
            # 1.13 m parabolic white HGA + tripod feed horn, JAXA TIR camera baffle & 2× 6U CubeSat deployers!
            _draw_textured_box(0.0, 0.0, -0.15, 1.56, 1.56, 1.35, "mli_gold", (1.0, 0.96, 0.84), uv_rep=1.6)
            _draw_textured_box(0.0, 0.0, 0.66, 1.60, 1.60, 0.38, "mli_black", (1.0, 1.0, 1.0), uv_rep=1.4)
            _draw_textured_box(0.0, -0.81, -0.15, 1.18, 0.05, 0.96, "osr_radiator", (1.0, 1.0, 1.0), uv_rep=1.4)
            for sx in (-0.79, 0.79):
                for sy in (-0.79, 0.79):
                    _draw_box(sx, sy, 0.05, 0.075, 0.075, 1.80, SILVER)
            _draw_solar_wing(0.88, 5.25, 0.0, 0.05, 1.24, n_panels=3, cell_col=BLUE)
            _draw_solar_wing(-0.88, -5.25, 0.0, 0.05, 1.24, n_panels=3, cell_col=BLUE)
            _draw_parabolic_dish(0.86, 0.86, 0.24, WHITE, n_rings=12, n_seg=38, oy=0.18)
            for a in (0.0, 2.094, 4.189):
                _draw_tube((0.66 * math.cos(a), 0.18 + 0.66 * math.sin(a), 1.04), (0.0, 0.18, 1.58), 0.025, SILVER, 8)
            _draw_frustum(1.52, 1.68, 0.11, 0.07, GOLD, n_seg=16, oy=0.18, cap_top=True)
            # Twin 6U CubeSat deployers on +Y face (Farinella + companion)
            _draw_textured_box(-0.46, 0.94, 0.28, 0.42, 0.28, 0.50, "silver_foil", (0.90, 0.94, 0.98), uv_rep=1.0)
            _draw_box(-0.46, 1.09, 0.28, 0.34, 0.03, 0.40, GOLD)
            _draw_textured_box(0.46, 0.94, 0.28, 0.42, 0.28, 0.50, "silver_foil", (0.90, 0.94, 0.98), uv_rep=1.0)
            _draw_box(0.46, 1.09, 0.28, 0.34, 0.03, 0.40, (0.20, 0.52, 0.88))
            # JAXA TIR thermal infrared imager & VIS framing cameras on optical deck
            _draw_frustum(0.85, 1.28, 0.20, 0.16, DARK, n_seg=18, ox=-0.40, oy=-0.46)
            _draw_frustum(0.85, 1.24, 0.16, 0.14, SILVER, n_seg=18, ox=0.40, oy=-0.46)
            _draw_tube((0.68, -0.68, 0.85), (0.98, -0.98, 1.18), 0.05, DARK, 10)  # Star tracker
            _draw_frustum(-1.30, -0.84, 0.32, 0.14, DARK, n_seg=22)

        elif k == "europa_clipper":
            # NASA Europa Clipper: tall white/silver Al-Zn radiation vault & propulsion cylinder, huge 3.0 m fixed HGA,
            # massive 30.5 m 5-panel LILT solar wings + iconic 17.6 m REASON HF/VHF ice-penetrating radar dipoles!
            _draw_textured_cylinder(-1.35, 1.15, 0.88, 0.92, "silver_foil", n_seg=28, uv_u=2.5, uv_v=1.5)
            _draw_textured_box(0.0, 0.0, -0.35, 1.28, 1.28, 1.22, "mli_gold", (0.98, 0.92, 0.78), uv_rep=1.4)
            _draw_textured_box(0.0, 0.66, -0.35, 0.95, 0.05, 0.90, "osr_radiator", (1.0, 1.0, 1.0), uv_rep=1.4)
            _draw_parabolic_dish(1.18, 1.32, 0.34, WHITE, n_rings=12, n_seg=40)
            for a in (0.0, 2.094, 4.189):
                _draw_tube((1.00 * math.cos(a), 1.00 * math.sin(a), 1.30), (0.0, 0.0, 2.06), 0.032, SILVER, 8)
            _draw_frustum(1.98, 2.16, 0.16, 0.10, GOLD, n_seg=16, cap_top=True)
            _draw_solar_wing(0.95, 6.55, 0.0, -0.15, 1.50, n_panels=5, cell_col=(0.06, 0.14, 0.40))
            _draw_solar_wing(-0.95, -6.55, 0.0, -0.15, 1.50, n_panels=5, cell_col=(0.06, 0.14, 0.40))
            # Iconic REASON ice-penetrating radar HF dipoles mounted across the solar wings
            for sgn in (-1.0, 1.0):
                _draw_tube((sgn * 3.85, -3.10, -0.25), (sgn * 3.85, 3.10, -0.25), 0.038, GOLD, 10)
            # 8.5 m ECM Magnetometer boom
            _draw_tube((0.0, 0.88, 0.15), (0.0, 4.10, 0.70), 0.034, SILVER, 10)
            _draw_box(0.0, 4.10, 0.70, 0.22, 0.22, 0.22, GOLD)
            _draw_frustum(-1.78, -1.35, 0.34, 0.16, DARK, n_seg=22)

        elif k in ("hayabusa", "hayabusa2"):
            # Museum-grade JAXA Hayabusa / Hayabusa2: quilted gold Kapton box bus + conductive black thermal panels,
            # twin 3-panel stiffened blue GaAs wings with root yokes, distinctive top white radial-line slot HGA(s),
            # iconic 1 m underside sampling horn with flared bell, carbon-phenolic SRC capsule, SCI impactor & 4× glowing μ10 ion thrusters!
            _draw_textured_box(0.0, 0.0, 0.0, 1.62, 1.42, 1.28, "mli_gold", (1.0, 0.95, 0.78), uv_rep=1.6)
            _draw_textured_box(0.0, 0.0, 0.66, 1.56, 1.36, 0.06, "mli_black", (1.0, 1.0, 1.0), uv_rep=1.2)
            _draw_textured_box(0.0, 0.73, 0.0, 1.10, 0.05, 0.85, "osr_radiator", (1.0, 1.0, 1.0), uv_rep=1.4)
            for sx in (-0.81, 0.81):
                for sy in (-0.71, 0.71):
                    _draw_box(sx, sy, 0.0, 0.07, 0.07, 1.34, SILVER)
            _draw_solar_wing(0.88, 4.55, 0.0, 0.05, 1.28, n_panels=3, cell_col=BLUE)
            _draw_solar_wing(-0.88, -4.55, 0.0, 0.05, 1.28, n_panels=3, cell_col=BLUE)
            if k == "hayabusa":
                # Hayabusa1: single large 1.5 m white parabolic dish on +Z deck
                _draw_parabolic_dish(0.68, 0.86, 0.18, WHITE, n_rings=10, n_seg=36)
                for a in (0.0, 2.094, 4.189):
                    _draw_tube((0.62 * math.cos(a), 0.62 * math.sin(a), 0.82), (0.0, 0.0, 1.28), 0.022, SILVER, 8)
            else:
                # Hayabusa2 signature twin side-by-side flat circular X-band & Ka-band HGA dishes on +Z deck!
                for ox, col_d in ((-0.42, WHITE), (0.42, (0.93, 0.94, 0.97))):
                    _draw_frustum(0.68, 0.79, 0.56, 0.56, col_d, n_seg=36, ox=ox, oy=0.0, cap_top=True)
                    _draw_frustum(0.79, 0.83, 0.56, 0.52, SILVER, n_seg=36, ox=ox, oy=0.0)
                    _draw_frustum(0.79, 0.88, 0.09, 0.06, GOLD, n_seg=14, ox=ox, oy=0.0, cap_top=True)
                # SCI (Small Carry-on Impactor) copper-lined canister & MASCOT bay on underside
                _draw_frustum(-0.88, -0.64, 0.24, 0.24, (0.78, 0.44, 0.22), n_seg=18, ox=0.52, oy=0.34, cap_bottom=True)
                _draw_box(-0.54, 0.36, -0.76, 0.32, 0.28, 0.22, SILVER)  # MASCOT lander bay
            # Iconic 1 m underside titanium sampling horn (-Z) with flared collector cone
            _draw_frustum(-1.38, -0.64, 0.14, 0.11, SILVER, n_seg=22)
            _draw_frustum(-1.62, -1.38, 0.30, 0.14, (0.86, 0.88, 0.92), n_seg=24)
            # Conical black carbon-phenolic Sample Return Capsule (SRC) mounted on +Y face
            GL.glPushMatrix()
            GL.glTranslatef(0.0, 0.78, -0.04)
            GL.glRotatef(-90.0, 1.0, 0.0, 0.0)
            _draw_frustum(0.0, 0.28, 0.44, 0.12, (0.18, 0.19, 0.22), n_seg=28, cap_top=True)
            GL.glPopMatrix()
            # 4× glowing cyan-blue μ10 Xenon ion thruster nozzles inside silver mounting bay on -Y face!
            _draw_box(0.0, -0.74, 0.0, 1.10, 0.08, 0.88, SILVER)
            for sx in (-0.34, 0.34):
                for sz in (-0.25, 0.25):
                    GL.glPushMatrix()
                    GL.glTranslatef(sx, -0.78, sz)
                    GL.glRotatef(90.0, 1.0, 0.0, 0.0)
                    _draw_frustum(0.0, 0.14, 0.14, 0.12, DARK, n_seg=16)
                    _draw_frustum(0.10, 0.18, 0.11, 0.10, (0.28, 0.76, 1.0), n_seg=16, cap_top=True)
                    GL.glPopMatrix()

        elif k == "mmx":
            # Museum-grade JAXA MMX (Martian Moons eXploration): signature 3-module vertical stack
            # (Propulsion Module w/ 4 splayed Phobos landing legs + gold Exploration Module w/ twin 4-panel wings,
            # CNES/DLR IDEFIX rover & corer arm + silver Return Module w/ 1.6 m white HGA & carbon SRC capsule)!
            # 1. Bottom Propulsion Module (octagonal silver/white MLI + 500 N main engine bell)
            _draw_textured_cylinder(-1.52, -0.35, 1.18, 1.18, "silver_foil", n_seg=12, uv_u=2.6, uv_v=1.3)
            _draw_frustum(-1.95, -1.52, 0.38, 0.18, DARK, n_seg=24)  # 500 N bipropellant main engine
            # 2. Middle Exploration Module (quilted gold Kapton bus + OSR radiators + IDEFIX rover + sampler corer)
            _draw_textured_box(0.0, 0.0, 0.26, 1.82, 1.82, 1.18, "mli_gold", (1.0, 0.94, 0.78), uv_rep=1.6)
            _draw_textured_box(0.0, -0.93, 0.26, 1.25, 0.05, 0.85, "osr_radiator", (1.0, 1.0, 1.0), uv_rep=1.4)
            for sx in (-0.91, 0.91):
                for sy in (-0.91, 0.91):
                    _draw_box(sx, sy, 0.26, 0.08, 0.08, 1.24, SILVER)
            # 3. Top Return Module (compact silver-foil octagonal stage + 1.6 m white HGA + conical SRC)
            _draw_textured_cylinder(0.86, 1.54, 0.92, 0.70, "silver_foil", n_seg=12, uv_u=2.0, uv_v=1.0)
            _draw_parabolic_dish(1.54, 0.84, 0.22, WHITE, n_rings=10, n_seg=34)
            for a in (0.0, 2.094, 4.189):
                _draw_tube((0.62 * math.cos(a), 0.62 * math.sin(a), 1.68), (0.0, 0.0, 2.18), 0.025, SILVER, 8)
            _draw_frustum(2.12, 2.26, 0.11, 0.07, GOLD, n_seg=14, cap_top=True)
            # Carbon-phenolic Sample Return Capsule mounted on side of Return Module
            GL.glPushMatrix()
            GL.glTranslatef(0.0, -0.78, 1.18)
            GL.glRotatef(90.0, 1.0, 0.0, 0.0)
            _draw_frustum(0.0, 0.26, 0.42, 0.14, (0.18, 0.19, 0.22), n_seg=24, cap_top=True)
            GL.glPopMatrix()
            # Twin 4-panel GaAs solar wings
            _draw_solar_wing(0.98, 5.45, 0.0, 0.36, 1.24, n_panels=4, cell_col=BLUE)
            _draw_solar_wing(-0.98, -5.45, 0.0, 0.36, 1.24, n_panels=4, cell_col=BLUE)
            # 4× splayed articulated Phobos landing legs with shock struts & circular footpads!
            for ang in (0.785, 2.356, 3.927, 5.498):
                ca, sa = math.cos(ang), math.sin(ang)
                _draw_tube((0.95 * ca, 0.95 * sa, -1.25), (1.82 * ca, 1.82 * sa, -2.28), 0.060, SILVER, 10)
                _draw_tube((0.92 * ca, 0.92 * sa, -0.62), (1.42 * ca, 1.42 * sa, -1.80), 0.036, GOLD, 8)
                _draw_frustum(-2.34, -2.24, 0.28, 0.22, DARK, n_seg=18, ox=1.82 * ca, oy=1.82 * sa, cap_top=True, cap_bottom=True)
            # Phobos pneumatic/core-drilling sampling arm extending downward from Exploration Module
            _draw_tube((0.55, 0.55, -0.35), (0.85, 0.85, -1.95), 0.045, SILVER, 10)
            _draw_frustum(-2.12, -1.95, 0.12, 0.09, GOLD, n_seg=14, ox=0.85, oy=0.85)
            # CNES/DLR IDEFIX rover visibly mounted on +Y deck with 4 wheels
            _draw_box(0.0, 1.06, 0.24, 0.52, 0.30, 0.38, (0.90, 0.92, 0.95))
            _draw_textured_box(0.0, 1.22, 0.24, 0.44, 0.03, 0.30, "solar", (1.0, 1.0, 1.0), uv_rep=1.0)
            for wx in (-0.22, 0.22):
                for wz in (0.08, 0.40):
                    _draw_frustum(wz - 0.05, wz + 0.05, 0.09, 0.09, DARK, n_seg=12, ox=wx, oy=1.06)

        elif k == "mars_express":
            # Museum-grade ESA Mars Express: quilted black/gold MLI cube bus + white OSR radiator,
            # twin 12 m 4-panel GaAs solar wings, 1.65 m fixed white parabolic HGA on +Y face w/ tripod,
            # recessed Beagle-2 adapter ring on +Z, and iconic 40 m tip-to-tip MARSIS radar dipole + 7 m monopole!
            _draw_textured_box(0.0, 0.0, 0.0, 1.54, 1.68, 1.44, "mli_gold", (0.96, 0.88, 0.70), uv_rep=1.6)
            _draw_textured_box(0.0, 0.0, 0.74, 1.50, 1.64, 0.08, "mli_black", (1.0, 1.0, 1.0), uv_rep=1.4)
            _draw_textured_box(0.0, -0.86, 0.0, 1.15, 0.05, 1.02, "osr_radiator", (1.0, 1.0, 1.0), uv_rep=1.4)
            # Recessed Beagle-2 separation ring on +Z deck + HRSC stereo optical baffle
            _draw_frustum(0.76, 0.86, 0.48, 0.44, SILVER, n_seg=28)
            _draw_frustum(0.76, 1.12, 0.16, 0.14, DARK, n_seg=18, ox=-0.46, oy=-0.42)
            _draw_solar_wing(0.86, 5.25, 0.0, 0.0, 1.18, n_panels=4, cell_col=(0.08, 0.16, 0.44))
            _draw_solar_wing(-0.86, -5.25, 0.0, 0.0, 1.18, n_panels=4, cell_col=(0.08, 0.16, 0.44))
            _draw_parabolic_dish(0.0, 0.90, 0.26, WHITE, axis="y", oy=0.88)
            # Iconic 40 m tip-to-tip MARSIS subsurface radar dipole booms + 7 m perpendicular monopole
            _draw_tube((-6.4, -0.45, -0.68), (6.4, -0.45, -0.68), 0.036, (0.90, 0.76, 0.36), 12)
            _draw_tube((0.0, -0.45, -0.68), (0.0, -0.45, -2.75), 0.030, SILVER, 10)
            _draw_frustum(-1.18, -0.74, 0.30, 0.14, DARK, n_seg=22)

        elif k == "bepicolombo":
            # Museum-grade ESA/JAXA BepiColombo Mercury Cruise Stack (bottom to top):
            # 1. MTM (Mercury Transfer Module): white ceramic/silver thermal bus, 4× glowing T6 xenon ion engines, 30 m twin 5-panel solar wings
            # 2. MPO (Mercury Planetary Orbiter): white ceramic Nextel bus, glossy OSR radiator face, high-temp HGA dish & side solar wing
            # 3. MOSIF octagonal sunshield & JAXA Mio spinning magnetospheric orbiter peeking at top!
            _draw_textured_box(0.0, 0.0, -1.55, 1.85, 1.85, 1.35, "silver_foil", (0.95, 0.96, 0.98), uv_rep=1.5)
            _draw_textured_box(0.0, 0.94, -1.55, 1.45, 0.05, 1.02, "osr_radiator", (1.0, 1.0, 1.0), uv_rep=1.5)
            # 4× QinetiQ T6 xenon ion thrusters on bottom of MTM
            for sx in (-0.42, 0.42):
                for sy in (-0.42, 0.42):
                    _draw_frustum(-2.42, -2.22, 0.18, 0.16, (0.28, 0.75, 1.0), n_seg=16, ox=sx, oy=sy, cap_bottom=True)
            # MTM massive 30 m twin 5-panel high-temperature GaAs solar wings
            _draw_solar_wing(1.02, 6.45, 0.0, -1.55, 1.38, n_panels=5, cell_col=BLUE)
            _draw_solar_wing(-1.02, -6.45, 0.0, -1.55, 1.38, n_panels=5, cell_col=BLUE)
            # MPO (ESA Mercury Planetary Orbiter) middle stack with white ceramic thermal tent + HGA dish
            _draw_textured_box(0.0, 0.0, 0.10, 1.72, 1.72, 1.82, "osr_radiator", (0.96, 0.97, 0.99), uv_rep=1.8)
            _draw_textured_box(0.0, -0.88, 0.10, 1.32, 0.05, 1.45, "mli_gold", (0.95, 0.90, 0.76), uv_rep=1.5)
            _draw_parabolic_dish(0.20, 0.68, 0.18, WHITE, axis="y", oy=0.95)
            # MOSIF white octagonal sunshield + JAXA Mio (MMO) spinning octagonal orbiter inside!
            _draw_frustum(1.02, 2.15, 1.25, 1.02, WHITE, n_seg=8, cap_top=False)
            _draw_textured_cylinder(1.55, 2.38, 0.78, 0.78, "solar", n_seg=8, uv_u=3.0, uv_v=1.5)
            _draw_parabolic_dish(2.40, 0.46, 0.12, WHITE, n_rings=7, n_seg=24)

        elif k in ("equuleus", "capstone"):
            # Deep-space 6U (EQUULEUS w/ AQUARIUS water thruster) / 12U (CAPSTONE) CubeSat
            w_bus = 1.08 if k == "capstone" else 0.72
            _draw_textured_box(0.0, 0.0, 0.0, w_bus, 1.05, 1.58, "mli_gold", (1.0, 0.94, 0.76), uv_rep=1.4)
            _draw_textured_box(0.0, 0.54, 0.0, w_bus * 0.82, 0.04, 1.28, "silver_foil", (0.94, 0.96, 1.0), uv_rep=1.0)
            for sx in (-w_bus * 0.5, w_bus * 0.5):
                for sy in (-0.525, 0.525):
                    _draw_box(sx, sy, 0.0, 0.065, 0.065, 1.66, SILVER)
            n_p = 4 if k == "capstone" else 3
            span_w = 4.45 if k == "capstone" else 3.55
            _draw_solar_wing(w_bus * 0.55, span_w, 0.0, 0.10, 0.94, n_panels=n_p, cell_col=BLUE)
            _draw_solar_wing(-w_bus * 0.55, -span_w, 0.0, 0.10, 0.94, n_panels=n_p, cell_col=BLUE)
            if k == "equuleus":
                # Flat gold-rimmed X-band patch array + AQUARIUS water-vapor resistojet dome & nozzle!
                _draw_box(0.0, 0.0, 0.82, 0.58, 0.72, 0.06, WHITE)
                _draw_frustum(-0.98, -0.78, 0.24, 0.14, SILVER, n_seg=18)
                _draw_frustum(-1.14, -0.96, 0.10, 0.06, (0.45, 0.78, 1.0), n_seg=14)
            else:
                _draw_parabolic_dish(0.80, 0.60, 0.16, WHITE, n_rings=8, n_seg=28)
                _draw_frustum(-1.08, -0.78, 0.20, 0.08, SILVER, n_seg=16)

        elif k in ("hiten", "isee3"):
            # Classic spin-stabilized cylindrical solar drum:
            # Hiten (ISAS MUSES-A): 1.4 m blue solar drum + gold end decks + 26-sided gold/blue Hagoromo lunar sub-satellite + S/X helical mast!
            # ISEE-3/ICE: 16-sided drum with twin solar belts + gold equatorial bay + long magnetometer & wire booms!
            h_drum = 1.35 if k == "isee3" else 0.92
            r_drum = 1.18 if k == "isee3" else 1.10
            _draw_textured_cylinder(-h_drum, h_drum, r_drum, r_drum, "solar", n_seg=16, uv_u=4.0, uv_v=2.0)
            if k == "isee3":
                _draw_textured_cylinder(-0.34, 0.34, r_drum + 0.03, r_drum + 0.03, "mli_gold", n_seg=16, uv_u=3.0, uv_v=1.0)
                _draw_tube((-5.2, 0.0, 0.0), (5.2, 0.0, 0.0), 0.022, SILVER, 8)
                _draw_tube((0.0, -5.2, 0.0), (0.0, 5.2, 0.0), 0.022, SILVER, 8)
                _draw_tube((0.0, 0.0, -2.55), (0.0, 0.0, 2.85), 0.055, WHITE, 12)
            else:
                _draw_frustum(h_drum, h_drum + 0.05, r_drum, r_drum, GOLD, n_seg=16, cap_top=True)
                _draw_frustum(-h_drum - 0.05, -h_drum, r_drum, r_drum, GOLD, n_seg=16, cap_bottom=True)
                # Iconic 26-sided polyhedral Hagoromo lunar orbiter perched on top of Hiten
                _draw_textured_cylinder(h_drum + 0.05, h_drum + 0.34, 0.34, 0.46, "mli_gold", n_seg=8, uv_u=2.0, uv_v=1.0)
                _draw_textured_cylinder(h_drum + 0.34, h_drum + 0.62, 0.46, 0.32, "solar", n_seg=8, uv_u=2.0, uv_v=1.0)
                _draw_frustum(h_drum + 0.62, h_drum + 0.66, 0.32, 0.10, GOLD, n_seg=8, cap_top=True)
                # Central S/X-band medium-gain helical antenna mast + equatorial optical star/sun sensor slits
                _draw_tube((0.0, 0.0, h_drum + 0.66), (0.0, 0.0, h_drum + 2.05), 0.052, SILVER, 12)
                _draw_frustum(h_drum + 1.90, h_drum + 2.12, 0.12, 0.08, WHITE, n_seg=16, cap_top=True)
                _draw_frustum(-h_drum - 0.35, -h_drum - 0.05, 0.16, 0.09, DARK, n_seg=16)

        elif k == "genesis":
            # NASA Genesis: gold octagonal bus, circular carbon-carbon Sample Return Capsule (open clamshell wafer deck),
            # twin fixed-span GaAs solar wings!
            _draw_textured_cylinder(-0.65, 0.55, 1.15, 1.15, "mli_gold", n_seg=8, uv_u=2.4, uv_v=1.0)
            _draw_frustum(0.55, 0.92, 1.05, 0.38, (0.22, 0.24, 0.28), n_seg=28, cap_top=True)
            _draw_frustum(0.56, 0.62, 0.72, 0.72, (0.76, 0.88, 0.98), n_seg=24, cap_top=True)
            _draw_solar_wing(1.18, 4.65, 0.0, 0.0, 1.10, n_panels=3, cell_col=BLUE)
            _draw_solar_wing(-1.18, -4.65, 0.0, 0.0, 1.10, n_panels=3, cell_col=BLUE)
            _draw_frustum(-1.05, -0.65, 0.32, 0.16, DARK, n_seg=18)

        elif k == "dart":
            # 1.8 x 1.9 x 2.6 m bus, two roll-out arrays of 8.5 m, DRACO telescope in front, ion engine behind (0.55 units per metre)
            _draw_textured_box(0, 0, 0, 0.99, 1.05, 1.43, "silver_foil", (0.93, 0.93, 0.96), uv_rep=1.4)
            for sx in (-0.5, 0.5):
                for sy in (-0.53, 0.53):
                    _draw_box(sx, sy, 0, 0.05, 0.05, 1.47, SILVER)
            for s in (1, -1):
                _draw_tube((s * 0.5, 0, 0), (s * 0.95, 0, 0), 0.05, SILVER, 10)
                _draw_textured_box(s * 3.2, 0, 0.02, 4.5, 1.3, 0.02, "solar", (1, 1, 1), uv_rep=3.0)
                _draw_box(s * 3.2, 0, 0.0, 4.5, 1.3, 0.02, (0.55, 0.50, 0.38))
                for sy in (-0.68, 0.68):                       # the booms that unroll it
                    _draw_tube((s * 0.92, sy, 0), (s * 5.48, sy, 0), 0.035, CARBON, 8)
                _draw_tube((s * 5.47, -0.72, 0), (s * 5.47, 0.72, 0), 0.06, SILVER, 10)
            _draw_frustum(0.71, 1.12, 0.17, 0.17, DARK, n_seg=24, ox=0.22, oy=0.1)
            _draw_parabolic_dish(0.80, 0.24, 0.02, WHITE, n_rings=4, n_seg=24, ox=-0.24, oy=-0.24)
            _draw_frustum(-0.92, -0.71, 0.24, 0.21, (0.28, 0.72, 1.0), n_seg=24, cap_bottom=True)

        elif k == "lucy":
            # two round arrays of 7.3 m, 15.8 m tip to tip, narrow bus with a 2 m dish, instruments on a platform at the end (0.72 units per metre)
            _draw_textured_box(0, 0, 0, 0.95, 0.95, 2.1, "mli_gold", (1.0, 0.93, 0.78), uv_rep=1.4)
            for s in (1, -1):
                _draw_tube((s * 0.45, 0, 0.35), (s * 0.95, 0, 0.35), 0.06, SILVER, 10)
                c = s * 3.06
                _draw_frustum(0.32, 0.36, 2.63, 2.63, (0.62, 0.52, 0.34), n_seg=40, ox=c, cap_bottom=True)
                _draw_frustum(0.36, 0.375, 2.58, 2.58, (0.09, 0.17, 0.40), n_seg=40, ox=c, cap_top=True)
                for a in np.arange(0.0, 2 * math.pi, math.pi / 5):
                    _draw_tube((c, 0, 0.385), (c + 2.6 * math.cos(a), 2.6 * math.sin(a), 0.385), 0.022, SILVER, 6)
                _draw_frustum(0.36, 0.46, 0.20, 0.20, SILVER, n_seg=20, ox=c, cap_top=True)
            _draw_parabolic_dish(1.12, 0.72, 0.20, WHITE, n_rings=10, n_seg=36)
            _draw_tube((0, 0, 1.1), (0, 0, 1.62), 0.03, SILVER, 8)
            _draw_tube((0, 0, -1.05), (0, 0, -1.45), 0.10, SILVER, 12)
            _draw_box(0, 0, -1.62, 0.95, 0.40, 0.34, DARK)
            _draw_frustum(-1.62, -1.10, 0.16, 0.16, CARBON, n_seg=18, ox=0.30, oy=0.34)
            _draw_frustum(-1.62, -1.26, 0.12, 0.12, SILVER, n_seg=18, ox=-0.30, oy=0.32)

        elif k == "psyche":
            # two cross-shaped arrays of five panels, 24.8 m tip to tip, 2 m dish, four Hall thrusters (0.46 units per metre)
            _draw_textured_box(0, 0, 0, 1.0, 1.1, 1.7, "mli_gold", (0.95, 0.90, 0.80), uv_rep=1.4)
            for s in (1, -1):
                _draw_tube((s * 0.5, 0, 0), (s * 1.05, 0, 0), 0.05, SILVER, 10)
                for j in range(3):
                    x = s * (1.75 + j * 1.52)
                    _draw_box(x, 0, 0, 1.46, 1.08, 0.035, (0.76, 0.80, 0.86))
                    _draw_textured_box(x, 0, 0.026, 1.40, 1.02, 0.014, "solar", (1, 1, 1), uv_rep=1.0)
                for y in (-1.13, 1.13):
                    _draw_box(s * 3.27, y, 0, 1.46, 1.08, 0.035, (0.76, 0.80, 0.86))
                    _draw_textured_box(s * 3.27, y, 0.026, 1.40, 1.02, 0.014, "solar", (1, 1, 1), uv_rep=1.0)
            _draw_parabolic_dish(0.92, 0.46, 0.12, WHITE, n_rings=8, n_seg=32)
            _draw_tube((0, 0.55, 0.6), (0, 1.55, 0.95), 0.025, SILVER, 8)
            _draw_box(0, 1.55, 0.95, 0.14, 0.14, 0.14, GOLD)
            for ox, oy in ((-0.3, -0.32), (0.3, -0.32), (-0.3, 0.32), (0.3, 0.32)):
                _draw_frustum(-1.0, -0.85, 0.13, 0.11, (0.28, 0.72, 1.0), n_seg=18, ox=ox, oy=oy, cap_bottom=True)

        elif k == "artemis2":
            # Orion: crew module 5 m wide, service module with four wings, 19 m tip to tip (0.56 units per metre)
            _draw_frustum(0.55, 0.80, 1.28, 1.40, (0.42, 0.33, 0.26), n_seg=48, cap_bottom=True)
            _draw_frustum(0.80, 2.05, 1.40, 0.52, (0.70, 0.72, 0.76), n_seg=48)
            _draw_frustum(2.05, 2.25, 0.52, 0.40, WHITE, n_seg=36, cap_top=True)
            for a in (0.6, 1.4, 2.2):
                _draw_box(1.0 * math.cos(a), 1.0 * math.sin(a), 1.42, 0.22, 0.22, 0.24, DARK)
            _draw_textured_cylinder(0.12, 0.55, 1.36, 1.36, "silver_foil", n_seg=48, uv_u=5.0, uv_v=0.8)
            _draw_textured_cylinder(-1.45, 0.12, 1.15, 1.15, "silver_foil", n_seg=48, uv_u=5.0, uv_v=2.0)
            _draw_frustum(-1.47, -1.45, 1.15, 1.15, (0.35, 0.36, 0.40), n_seg=48, cap_bottom=True)
            _draw_frustum(-2.15, -1.47, 0.50, 0.18, DARK, n_seg=32)
            for a in range(4):
                GL.glPushMatrix()
                GL.glRotatef(45.0 + 90.0 * a, 0, 0, 1)
                _draw_tube((1.1, 0, -1.0), (1.75, 0, -1.0), 0.05, SILVER, 10)
                for j in range(3):
                    _draw_box(2.35 + 1.27 * j, 0, -1.0, 1.20, 1.10, 0.035, (0.76, 0.80, 0.86))
                    _draw_textured_box(2.35 + 1.27 * j, 0, -0.974, 1.14, 1.04, 0.014, "solar", (1, 1, 1), uv_rep=1.0)
                GL.glPopMatrix()

        elif k == "gaia":
            # Iconic ESA Gaia: huge 10.2 m 12-panel circular deployable sunshield hat (silver Kapton top + radial ribs
            # + dark-blue solar cell underside ring) + matte quilted-black octagonal telescope payload tent with twin optical apertures!
            _draw_frustum(-0.78, -0.64, 3.92, 3.92, (0.82, 0.85, 0.90), n_seg=12, cap_top=True, cap_bottom=True)
            _draw_textured_cylinder(-0.86, -0.78, 3.78, 3.78, "solar", n_seg=12, uv_u=6.0, uv_v=2.0)
            # 12 radial sunshield structural stiffening ribs on top face
            for i_rib in range(12):
                a = i_rib * (2.0 * math.pi / 12.0)
                _draw_tube((1.55 * math.cos(a), 1.55 * math.sin(a), -0.62), (3.88 * math.cos(a), 3.88 * math.sin(a), -0.62), 0.028, SILVER, 6)
            # Octagonal matte quilted-black thermal payload tent + gold MLI base skirt
            _draw_textured_cylinder(-0.64, 1.60, 1.56, 1.36, "mli_black", n_seg=8, uv_u=3.0, uv_v=2.0)
            _draw_frustum(1.58, 1.62, 1.36, 0.01, (0.12, 0.14, 0.18), n_seg=8, cap_top=True)
            _draw_textured_cylinder(-0.64, -0.14, 1.64, 1.64, "mli_gold", n_seg=8, uv_u=2.6, uv_v=1.0)
            # Twin optical telescope viewing apertures separated by Gaia's 106.5 deg basic angle!
            for ang_deg in (0.0, 106.5):
                ar = math.radians(ang_deg)
                GL.glPushMatrix()
                GL.glRotatef(ang_deg, 0.0, 0.0, 1.0)
                _draw_box(1.48, 0.0, 0.65, 0.18, 0.68, 0.42, DARK)
                _draw_box(1.56, 0.0, 0.65, 0.04, 0.56, 0.30, (0.42, 0.68, 0.96))
                GL.glPopMatrix()
            # Underside service module & cold-gas micro-thruster ring
            _draw_textured_cylinder(-1.38, -0.86, 1.08, 1.24, "silver_foil", n_seg=16, uv_u=2.0, uv_v=1.0)
            _draw_frustum(-1.46, -1.38, 0.62, 0.62, WHITE, n_seg=24, cap_bottom=True)  # Phased-array antenna ring

        elif k == "gateway":
            # NASA Lunar Gateway (PPE + HALO habitation core + twin 60 kW ROSA roll-out solar wings + docking ports)
            _draw_textured_cylinder(-2.35, -0.55, 0.92, 0.98, "silver_foil", n_seg=24, uv_u=2.5, uv_v=1.5)
            _draw_textured_cylinder(-0.55, 1.55, 1.15, 1.15, "silver_foil", n_seg=28, uv_u=3.0, uv_v=2.0)
            _draw_frustum(1.55, 2.05, 1.15, 0.58, WHITE, n_seg=24, cap_top=True)
            _draw_frustum(-2.85, -2.35, 0.45, 0.65, DARK, n_seg=20)
            _draw_solar_wing(1.02, 5.85, 0.0, -1.35, 1.45, n_panels=5, cell_col=BLUE)
            _draw_solar_wing(-1.02, -5.85, 0.0, -1.35, 1.45, n_panels=5, cell_col=BLUE)
            for sy in (-1.0, 1.0):
                GL.glPushMatrix()
                GL.glTranslatef(0.0, sy * 1.15, 0.55)
                GL.glRotatef(-90.0 * sy, 1.0, 0.0, 0.0)
                _draw_frustum(0.0, 0.52, 0.48, 0.42, WHITE, n_seg=20, cap_top=True)
                GL.glPopMatrix()
            _draw_parabolic_dish(0.0, 0.62, 0.16, WHITE, axis="y", oy=1.72)

        elif k == "dawn":
            # NASA Dawn: compact graphite-composite box bus, 1.52 m fixed white HGA, huge 19.7 m 5-panel solar wings,
            # and triple glowing xenon NSTAR ion engines on aft face!
            _draw_textured_box(0.0, 0.0, 0.0, 1.38, 1.18, 1.56, "mli_gold", (0.28, 0.30, 0.36), uv_rep=1.4)
            _draw_textured_box(0.0, 0.0, -0.52, 1.42, 1.22, 0.46, "mli_gold", (0.98, 0.90, 0.72), uv_rep=1.4)
            _draw_solar_wing(0.82, 6.25, 0.0, 0.10, 1.32, n_panels=5, cell_col=BLUE)
            _draw_solar_wing(-0.82, -6.25, 0.0, 0.10, 1.32, n_panels=5, cell_col=BLUE)
            _draw_parabolic_dish(0.82, 0.88, 0.22, WHITE, n_rings=9, n_seg=32)
            for a in (0.0, 2.094, 4.189):
                _draw_tube((0.68 * math.cos(a), 0.68 * math.sin(a), 0.95), (0.0, 0.0, 1.52), 0.025, SILVER, 8)
            # Triple NSTAR Xenon ion thrusters on -Z deck
            for ox, oy in ((-0.36, 0.0), (0.36, 0.0), (0.0, 0.38)):
                _draw_frustum(-1.05, -0.78, 0.22, 0.19, (0.28, 0.72, 1.0), n_seg=18, ox=ox, oy=oy, cap_bottom=True)

        elif k == "galileo":
            # NASA Galileo: iconic 4.8 m umbrella-ribbed HGA, spun gold-MLI bus, dual RTG booms, 11 m MAG boom & Jupiter probe
            _draw_textured_cylinder(-0.85, 0.55, 0.95, 1.05, "mli_gold", n_seg=10, uv_u=2.4, uv_v=1.2)
            _draw_parabolic_dish(0.62, 1.55, 0.46, (0.88, 0.85, 0.78), n_rings=8, n_seg=18)
            _draw_tube((0.0, 0.0, 0.62), (0.0, 0.0, 2.15), 0.08, WHITE, 12)
            # Dual GPHS-RTG booms
            for ang in (0.55, 3.69):
                ca, sa = math.cos(ang), math.sin(ang)
                _draw_tube((0.95 * ca, 0.95 * sa, -0.15), (3.45 * ca, 3.45 * sa, -0.35), 0.045, SILVER, 8)
                _draw_frustum(-0.72, -0.05, 0.20, 0.20, DARK, n_seg=12, ox=3.35 * ca, oy=3.35 * sa, cap_top=True, cap_bottom=True)
            # 11 m Magnetometer boom
            _draw_tube((0.0, 0.95, -0.25), (0.0, 5.45, -0.65), 0.032, SILVER, 8)
            # Underside Jupiter atmospheric entry probe heatshield
            _draw_frustum(-1.38, -0.85, 0.15, 0.72, (0.28, 0.25, 0.22), n_seg=24, cap_bottom=True)

        elif k == "messenger":
            # NASA MESSENGER: iconic white curved ceramic sunshade facing +Y, gold-MLI composite bus, twin solar wings & 3.6 m MAG boom
            _draw_textured_box(0.0, -0.15, 0.0, 1.42, 1.25, 1.55, "mli_gold", (0.98, 0.92, 0.76), uv_rep=1.5)
            # Curved white Nextel ceramic sunshade protecting bus from 11-sun Mercury flux
            _draw_box(0.0, 0.78, 0.05, 2.15, 0.10, 2.35, WHITE)
            _draw_box(-1.05, 0.62, 0.05, 0.35, 0.10, 2.35, (0.92, 0.93, 0.96))
            _draw_box(1.05, 0.62, 0.05, 0.35, 0.10, 2.35, (0.92, 0.93, 0.96))
            _draw_solar_wing(0.85, 4.45, -0.25, 0.0, 1.05, n_panels=2, cell_col=BLUE)
            _draw_solar_wing(-0.85, -4.45, -0.25, 0.0, 1.05, n_panels=2, cell_col=BLUE)
            _draw_tube((0.0, -0.78, 0.0), (0.0, -3.95, -0.25), 0.038, SILVER, 10)
            _draw_box(0.0, -3.95, -0.25, 0.22, 0.22, 0.22, GOLD)
            _draw_frustum(-1.18, -0.78, 0.28, 0.14, DARK, n_seg=18)

        else:
            _draw_box(0, 0, 0, 1.2, 1.2, 1.4, GOLD)
            _draw_solar_wing(0.7, 3.2, 0, 0, 0.9, n_panels=3, cell_col=BLUE)
            _draw_solar_wing(-0.7, -3.2, 0, 0, 0.9, n_panels=3, cell_col=BLUE)


# models from ESA's SciFleet: scale and azimuth of the camera
ESA_VIEW = {"bepicolombo": (6.6, 38.0), "euclid": (3.3, -128.0), "gaia": (3.3, 38.0), "juice": (4.9, 60.0), "lisa_pathfinder": (3.0, 38.0),
            "mars_express": (12.5, 75.0), "rosetta": (5.2, 30.0), "smart_1": (5.2, 80.0), "soho": (4.1, 38.0), "solar_orbiter": (5.0, 38.0)}


def view_of(key: str) -> tuple[float, float, float]:
    """Camera distance, elevation and azimuth that show this spacecraft well."""
    from .nasa_meshes import esa_mesh
    if esa_mesh(key):
        return 12.6, 24.0, ESA_VIEW[key][1]
    dist = {"cubesat_3u": 15.0, "cubesat_6u": 15.0, "hubble": 17.4, "iss": 14.8, "voyager": 14.2, "rosetta": 14.2, "juno": 14.0,
            "mro": 14.0, "hera": 14.8, "dart": 14.6, "lucy": 15.0, "psyche": 14.4, "juice": 15.8, "lro": 14.0}.get(key, 12.6)
    az = {"jwst": -42.0, "hubble": 48.0, "euclid": -128.0, "hera": 116.0, "juice": 122.0, "lro": -138.0, "dart": 112.0, "lucy": 112.0, "psyche": 112.0}.get(key, 38.0)
    return dist, 24.0, az
