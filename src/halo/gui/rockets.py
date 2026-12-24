"""Textured procedural 3D OpenGL models for all 15 Halo launch vehicles.

Built for OpenGL 2.1 Compatibility Profile (macOS, Linux, Windows) inside
``pyqtgraph.opengl.GLViewWidget``. Each rocket is constructed to true physical
height & diameter in meters with authentic multi-stage profiles, boosters/SRBs,
engine bells, landing legs, grid fins, aero flaps, livery bands, and an optional
translucent fairing cutaway displaying the user's stowed spacecraft to scale.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL

from .planets import _ctx_key, _pop_item_matrices, _push_item_matrices

# Per-GL-context painted rocket livery & agency logo textures
_ROCKET_TEX_CACHE: dict[tuple[int, str], int] = {}


def _make_livery_texture(fam: str) -> int:
    """Generate a crisp 512x512 painted fuselage livery + logo texture via PIL and upload to OpenGL."""
    key = (_ctx_key(), fam)
    if key in _ROCKET_TEX_CACHE:
        return _ROCKET_TEX_CACHE[key]
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return 0
    W, H = 512, 512
    # Base hull color & branding per rocket family
    styles = {
        "falcon9_asds":       ((238, 240, 244), "SPACEX",   (24, 52, 112),  "US",  True),
        "falcon9_exp":        ((242, 244, 248), "SPACEX",   (24, 52, 112),  "US",  False),
        "falcon_heavy_reuse": ((240, 242, 246), "SPACEX",   (24, 52, 112),  "US",  True),
        "falcon_heavy_exp":   ((242, 244, 248), "SPACEX",   (24, 52, 112),  "US",  False),
        "ariane62":           ((242, 244, 248), "ARIANE 6", (22, 68, 165),  "EU",  False),
        "ariane64":           ((242, 244, 248), "ARIANE 6", (22, 68, 165),  "EU",  False),
        "sls":                ((210, 108, 44),  "NASA",     (24, 62, 148),  "US",  False),
        "shuttle":            ((242, 244, 248), "USA",      (22, 52, 128),  "US",  False),
        "vulcan2":            ((242, 244, 248), "VULCAN",   (185, 32, 36),  "US",  False),
        "vulcan4":            ((242, 244, 248), "VULCAN",   (185, 32, 36),  "US",  False),
        "ariane5":            ((242, 244, 248), "ARIANE 5", (22, 68, 165),  "EU",  False),
        "atlas401":           ((186, 118, 66),  "ATLAS V",  (242, 244, 248), "US", False),
        "atlas551":           ((186, 118, 66),  "ATLAS V",  (242, 244, 248), "US", False),
        "delta4h":            ((206, 110, 50),  "DELTA IV", (242, 244, 248), "US", False),
        "titan3e":            ((226, 228, 230), "TITAN",    (40, 48, 62),   "US",  False),
        "vulcan6":            ((242, 244, 248), "VULCAN",   (185, 32, 36),  "US",  False),
        "new_glenn":          ((240, 243, 248), "BLUE",     (28, 86, 186),  "US",  True),
        "electron":           ((32, 34, 40),    "ELECTRON", (215, 38, 46),  "NZ",  False),
        "h3":                 ((194, 96, 48),   "JAXA H3",  (205, 32, 44),  "JP",  False),
        "vega":               ((242, 244, 248), "VEGA-C",   (22, 68, 165),  "EU",  False),
        "starship":           ((190, 196, 206), "STARSHIP", (40, 48, 62),   "US",  False),
    }
    bg, label, accent, flag, soot = styles.get(fam, ((238, 240, 244), "HALO", (36, 98, 185), "US", False))
    im = Image.new("RGBA", (W, H), (*bg, 255))
    dr = ImageDraw.Draw(im)

    # Subtle panel seams + weld rings
    for y in range(64, H, 64):
        dr.line([(0, y), (W, y)], fill=(max(0, bg[0] - 28), max(0, bg[1] - 28), max(0, bg[2] - 26), 140), width=2)
    # Reentry soot gradient near bottom of reusable first stages (Falcon 9 / New Glenn)
    if soot:
        for y in range(int(H * 0.58), H):
            frac = (y - H * 0.58) / (H * 0.42)
            a = int(115 * frac * frac)
            dr.line([(0, y), (W, y)], fill=(38, 36, 34, a), width=1)

    # Crisp colored livery bands
    dr.rectangle([0, 24, W, 44], fill=(*accent, 255))
    dr.rectangle([0, H - 46, W, H - 30], fill=(*accent, 255))

    # Draw flag emblem + vertical logo on opposite sides (u=0.25 and u=0.75) so visible from any angle!
    try:
        font = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 26)
    except Exception:
        font = ImageFont.load_default()

    for cx in (128, 384):
        # Mini flag insignia at upper fuselage
        fx0, fy0, fw, fh = cx - 28, 68, 56, 34
        if flag == "US":
            dr.rectangle([fx0, fy0, fx0 + fw, fy0 + fh], fill=(245, 245, 248, 255))
            for s in range(0, 7, 2):
                sy = fy0 + int(s * fh / 7)
                dr.rectangle([fx0, sy, fx0 + fw, sy + max(3, fh // 7)], fill=(190, 32, 42, 255))
            dr.rectangle([fx0, fy0, fx0 + 24, fy0 + 18], fill=(24, 52, 128, 255))
        elif flag == "EU":
            dr.rectangle([fx0, fy0, fx0 + fw, fy0 + fh], fill=(18, 58, 152, 255))
            for k in range(12):
                ang = 2 * math.pi * k / 12
                sx = fx0 + fw / 2 + 10 * math.cos(ang)
                sy = fy0 + fh / 2 + 10 * math.sin(ang)
                dr.ellipse([sx - 1.5, sy - 1.5, sx + 1.5, sy + 1.5], fill=(255, 212, 42, 255))
        elif flag == "JP":
            dr.rectangle([fx0, fy0, fx0 + fw, fy0 + fh], fill=(248, 248, 250, 255))
            dr.ellipse([cx - 10, fy0 + 7, cx + 10, fy0 + 27], fill=(196, 24, 42, 255))
        else:
            dr.rectangle([fx0, fy0, fx0 + fw, fy0 + fh], fill=(*accent, 255))

        # Vertical stacked provider lettering along fuselage
        y_txt = 128
        for ch in label:
            dr.text((cx - 9, y_txt), ch, fill=(*accent, 255), font=font)
            y_txt += 30

    raw = im.tobytes("raw", "RGBA")
    tid = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, W, H, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, raw)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    _ROCKET_TEX_CACHE[key] = tid
    return tid


def _draw_textured_cylinder(z0: float, z1: float, r: float, fam: str,
                            n_seg: int = 36, ox: float = 0.0, oy: float = 0.0):
    """Draw a fuselage cylinder wrapped with its PIL-painted agency/provider logo texture."""
    tid = _make_livery_texture(fam)
    if not tid:
        _draw_frustum(z0, z1, r, r, (0.93, 0.94, 0.96), n_seg=n_seg, cap_bottom=True, ox=ox, oy=oy)
        return
    th = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    us = np.linspace(0.0, 1.0, n_seg + 1)
    GL.glEnable(GL.GL_TEXTURE_2D)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glColor4f(1.0, 1.0, 1.0, 1.0)
    GL.glBegin(GL.GL_TRIANGLE_STRIP)
    for u, a in zip(us, th):
        c, s = math.cos(a), math.sin(a)
        GL.glNormal3f(c, s, 0.0)
        GL.glTexCoord2f(float(u), 1.0)
        GL.glVertex3f(float(ox + r * c), float(oy + r * s), float(z0))
        GL.glTexCoord2f(float(u), 0.0)
        GL.glVertex3f(float(ox + r * c), float(oy + r * s), float(z1))
    GL.glEnd()
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    GL.glDisable(GL.GL_TEXTURE_2D)


def _draw_frustum(z0: float, z1: float, r0: float, r1: float,
                  color: tuple[float, float, float], alpha: float = 1.0,
                  n_seg: int = 32, cap_bottom: bool = False, cap_top: bool = False,
                  ox: float = 0.0, oy: float = 0.0):
    """Draw a smooth-shaded vertical cylinder/frustum from z0..z1 centered at (ox, oy)."""
    if z1 <= z0 or (r0 <= 1e-6 and r1 <= 1e-6):
        return
    dz = z1 - z0
    dr = r0 - r1
    n_len = math.hypot(dz, dr) or 1.0
    nr, nz = dz / n_len, dr / n_len
    th = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    ct, st = np.cos(th), np.sin(th)
    GL.glColor4f(color[0], color[1], color[2], alpha)
    GL.glBegin(GL.GL_TRIANGLE_STRIP)
    for c, s in zip(ct, st):
        GL.glNormal3f(float(c * nr), float(s * nr), float(nz))
        GL.glVertex3f(float(ox + r0 * c), float(oy + r0 * s), float(z0))
        GL.glVertex3f(float(ox + r1 * c), float(oy + r1 * s), float(z1))
    GL.glEnd()
    if cap_bottom and r0 > 1e-6:
        GL.glBegin(GL.GL_TRIANGLE_FAN)
        GL.glNormal3f(0.0, 0.0, -1.0)
        GL.glVertex3f(float(ox), float(oy), float(z0))
        for c, s in zip(ct[::-1], st[::-1]):
            GL.glVertex3f(float(ox + r0 * c), float(oy + r0 * s), float(z0))
        GL.glEnd()
    if cap_top and r1 > 1e-6:
        GL.glBegin(GL.GL_TRIANGLE_FAN)
        GL.glNormal3f(0.0, 0.0, 1.0)
        GL.glVertex3f(float(ox), float(oy), float(z1))
        for c, s in zip(ct, st):
            GL.glVertex3f(float(ox + r1 * c), float(oy + r1 * s), float(z1))
        GL.glEnd()


def _draw_ogive(z0: float, z1: float, r0: float, color: tuple[float, float, float],
                alpha: float = 1.0, n_rings: int = 12, n_seg: int = 32,
                ox: float = 0.0, oy: float = 0.0, blunt: float = 0.06, power: float = 1.45):
    """Draw a smooth tangent-ogive nose cone / payload fairing."""
    ts = np.linspace(0.0, 1.0, n_rings + 1)
    zs = z0 + (z1 - z0) * ts
    rs = r0 * np.maximum(0.0, 1.0 - (1.0 - blunt) * (ts ** power))
    rs[-1] = 0.0
    for i in range(n_rings):
        _draw_frustum(float(zs[i]), float(zs[i + 1]), float(rs[i]), float(rs[i + 1]),
                      color, alpha=alpha, n_seg=n_seg, ox=ox, oy=oy)


def _draw_box(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float,
              color: tuple[float, float, float], alpha: float = 1.0):
    """Draw an axis-aligned shaded rectangular prism."""
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz
    GL.glColor4f(color[0], color[1], color[2], alpha)
    GL.glBegin(GL.GL_QUADS)
    # +X, -X, +Y, -Y, +Z, -Z
    GL.glNormal3f(1, 0, 0)
    GL.glVertex3f(x1, y0, z0); GL.glVertex3f(x1, y1, z0); GL.glVertex3f(x1, y1, z1); GL.glVertex3f(x1, y0, z1)
    GL.glNormal3f(-1, 0, 0)
    GL.glVertex3f(x0, y1, z0); GL.glVertex3f(x0, y0, z0); GL.glVertex3f(x0, y0, z1); GL.glVertex3f(x0, y1, z1)
    GL.glNormal3f(0, 1, 0)
    GL.glVertex3f(x1, y1, z0); GL.glVertex3f(x0, y1, z0); GL.glVertex3f(x0, y1, z1); GL.glVertex3f(x1, y1, z1)
    GL.glNormal3f(0, -1, 0)
    GL.glVertex3f(x0, y0, z0); GL.glVertex3f(x1, y0, z0); GL.glVertex3f(x1, y0, z1); GL.glVertex3f(x0, y0, z1)
    GL.glNormal3f(0, 0, 1)
    GL.glVertex3f(x0, y0, z1); GL.glVertex3f(x1, y0, z1); GL.glVertex3f(x1, y1, z1); GL.glVertex3f(x0, y1, z1)
    GL.glNormal3f(0, 0, -1)
    GL.glVertex3f(x0, y1, z0); GL.glVertex3f(x1, y1, z0); GL.glVertex3f(x1, y0, z0); GL.glVertex3f(x0, y0, z0)
    GL.glEnd()


def _draw_nozzle_cluster(z_top: float, z_bot: float, r_core: float, n_engines: int,
                         ox: float = 0.0, oy: float = 0.0):
    """Draw a realistic cluster of dark metallic bell nozzles underneath a stage."""
    bell_col = (0.20, 0.22, 0.26)
    if n_engines <= 1:
        _draw_frustum(z_bot, z_top, r_core * 0.62, r_core * 0.24, bell_col, n_seg=20, ox=ox, oy=oy)
        return
    if n_engines <= 4:
        r_ring = r_core * 0.48
        r_bell = r_core * 0.36
        for k in range(n_engines):
            a = 2.0 * math.pi * k / n_engines + math.pi / 4.0
            _draw_frustum(z_bot, z_top, r_bell, r_bell * 0.42, bell_col, n_seg=16,
                          ox=ox + r_ring * math.cos(a), oy=oy + r_ring * math.sin(a))
        return
    # Center engine + outer ring (Merlin 9, BE-4 7, Raptor 33 outer ring)
    n_outer = min(n_engines - 1, 14)
    r_bell = r_core * (0.20 if n_outer >= 10 else 0.24)
    r_ring = r_core * 0.68
    _draw_frustum(z_bot, z_top, r_bell, r_bell * 0.42, bell_col, n_seg=14, ox=ox, oy=oy)
    for k in range(n_outer):
        a = 2.0 * math.pi * k / n_outer
        _draw_frustum(z_bot, z_top, r_bell, r_bell * 0.42, bell_col, n_seg=14,
                      ox=ox + r_ring * math.cos(a), oy=oy + r_ring * math.sin(a))


def _draw_grid_fins(z_pos: float, r_core: float, fin_w: float, fin_l: float,
                    n_fins: int = 4, ox: float = 0.0, oy: float = 0.0):
    col = (0.26, 0.29, 0.34)
    for k in range(n_fins):
        ang = math.degrees(2.0 * math.pi * k / n_fins) + 45.0
        GL.glPushMatrix()
        GL.glTranslatef(float(ox), float(oy), float(z_pos))
        GL.glRotatef(float(ang), 0.0, 0.0, 1.0)
        _draw_box(r_core + 0.5 * fin_l, 0.0, 0.0, fin_l, fin_w, fin_w * 0.24, col)
        GL.glPopMatrix()


def _draw_landing_legs(z_bot: float, leg_h: float, r_core: float, n_legs: int = 4,
                       ox: float = 0.0, oy: float = 0.0, color=(0.14, 0.15, 0.18)):
    """Folded aerodynamic carbon landing legs hugging the booster base."""
    for k in range(n_legs):
        ang = math.degrees(2.0 * math.pi * k / n_legs)
        GL.glPushMatrix()
        GL.glTranslatef(float(ox), float(oy), float(z_bot))
        GL.glRotatef(float(ang), 0.0, 0.0, 1.0)
        # Tapered leg fairing
        GL.glColor4f(*color, 1.0)
        w0 = r_core * 0.34
        w1 = r_core * 0.10
        d0 = r_core + r_core * 0.22
        d1 = r_core + r_core * 0.03
        GL.glBegin(GL.GL_QUADS)
        GL.glNormal3f(1, 0, 0.12)
        GL.glVertex3f(d0, -w0, 0.0); GL.glVertex3f(d0, w0, 0.0)
        GL.glVertex3f(d1, w1, leg_h); GL.glVertex3f(d1, -w1, leg_h)
        GL.glNormal3f(0, 1, 0)
        GL.glVertex3f(r_core, w0, 0.0); GL.glVertex3f(d0, w0, 0.0)
        GL.glVertex3f(d1, w1, leg_h); GL.glVertex3f(r_core, w1, leg_h)
        GL.glNormal3f(0, -1, 0)
        GL.glVertex3f(d0, -w0, 0.0); GL.glVertex3f(r_core, -w0, 0.0)
        GL.glVertex3f(r_core, -w1, leg_h); GL.glVertex3f(d1, -w1, leg_h)
        GL.glEnd()
        GL.glPopMatrix()


def _draw_aero_flap(z0: float, z1: float, r_core: float, span: float, side: float,
                    color=(0.12, 0.13, 0.16)):
    """Swept Starship-style aerodynamic flap on +X or -X side."""
    t = 0.35
    x_in = side * (r_core * 0.92)
    x_out = side * (r_core + span)
    zm = z0 + 0.72 * (z1 - z0)
    GL.glColor4f(*color, 1.0)
    for sy, ny in ((t, 1.0), (-t, -1.0)):
        GL.glBegin(GL.GL_POLYGON)
        GL.glNormal3f(0.0, ny, 0.0)
        GL.glVertex3f(x_in, sy, z0)
        GL.glVertex3f(x_out, sy, z0 + 0.12 * (z1 - z0))
        GL.glVertex3f(x_out * 0.94, sy, zm)
        GL.glVertex3f(x_in, sy, z1)
        GL.glEnd()
    # Edge strips
    GL.glBegin(GL.GL_QUADS)
    GL.glNormal3f(side, 0.0, 0.0)
    GL.glVertex3f(x_out, -t, z0 + 0.12 * (z1 - z0))
    GL.glVertex3f(x_out, t, z0 + 0.12 * (z1 - z0))
    GL.glVertex3f(x_out * 0.94, t, zm)
    GL.glVertex3f(x_out * 0.94, -t, zm)
    GL.glEnd()


def _draw_srb(ox: float, oy: float, z0: float, h_cyl: float, h_cone: float, r: float,
              body_col=(0.92, 0.93, 0.95), band_col=(0.15, 0.18, 0.24), n_bands: int = 2):
    """Draw a solid rocket booster with nozzle, cylindrical body, livery bands, and nose cone."""
    noz_h = r * 1.15
    _draw_frustum(z0 - noz_h * 0.6, z0 + 0.2, r * 0.85, r * 0.45, (0.20, 0.22, 0.26), n_seg=20, ox=ox, oy=oy)
    _draw_frustum(z0, z0 + h_cyl, r, r, body_col, n_seg=24, cap_bottom=True, ox=ox, oy=oy)
    for k in range(n_bands):
        zb = z0 + h_cyl * (0.18 + 0.62 * k / max(n_bands, 1))
        _draw_frustum(zb, zb + h_cyl * 0.045, r * 1.008, r * 1.008, band_col, n_seg=24, ox=ox, oy=oy)
    _draw_ogive(z0 + h_cyl, z0 + h_cyl + h_cone, r, body_col, n_rings=8, n_seg=24, ox=ox, oy=oy, blunt=0.05)


def _vehicle_family(name: str) -> str:
    n = name.lower()
    if "electron" in n:
        return "electron"
    if "vega" in n:
        return "vega"
    if "neutron" in n:
        return "neutron"
    if "ariane 64" in n:
        return "ariane64"
    if "ariane 5" in n:
        return "ariane5"
    if "atlas" in n:
        return "atlas551" if "551" in n else "atlas401"
    if "delta" in n:
        return "delta4h"
    if "soyuz" in n:
        return "soyuz"
    if "titan" in n:
        return "titan3e"
    if "vc4" in n:
        return "vulcan4"
    if "ariane 62" in n or "ariane" in n:
        return "ariane62"
    if "falcon heavy" in n:
        return "falcon_heavy_reuse" if "recovered" in n else "falcon_heavy_exp"
    if "falcon 9" in n:
        return "falcon9_asds" if "recovered" in n else "falcon9_exp"
    if "h3" in n:
        return "h3"
    if "vc6" in n:
        return "vulcan6"
    if "vulcan" in n:
        return "vulcan2"
    if "new glenn" in n:
        return "new_glenn"
    if "shuttle" in n or "sts" in n:
        return "shuttle"
    if "saturn" in n:
        return "saturn_v"
    if "sls" in n:
        return "sls"
    if "starship" in n:
        return "starship"
    return "falcon9_asds"


class GLLaunchVehicleItem(gl.GLGraphicsItem.GLGraphicsItem):
    """High-detail 3D OpenGL launch vehicle model (units = meters, z = 0 at pad)."""

    def __init__(
        self,
        vehicle_name: str,
        *,
        height_m: float = 70.0,
        fairing_diam_m: float = 5.2,
        fairing_total_h_m: float = 11.4,
        fairing_cyl_h_m: float = 6.7,
        cutaway: bool = False,
        payload_diam_m: float = 0.0,
        payload_height_m: float = 0.0,
        payload_fits: bool = True,
        spin_deg: float = 0.0,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        parentItem=None,
    ):
        super().__init__(parentItem=parentItem)
        self.vehicle_name = str(vehicle_name)
        self.family = _vehicle_family(vehicle_name)
        self.height_m = float(height_m)
        self.fairing_diam_m = float(fairing_diam_m)
        self.fairing_total_h_m = float(fairing_total_h_m)
        self.fairing_cyl_h_m = float(fairing_cyl_h_m)
        self.cutaway = bool(cutaway)
        self.payload_diam_m = float(payload_diam_m)
        self.payload_height_m = float(payload_height_m)
        self.payload_fits = bool(payload_fits)
        self.spin_deg = float(spin_deg)
        self.offset_x = float(offset_x)
        self.offset_y = float(offset_y)
        # Optional 3D flight pose for live launch-to-orbit animation
        self.flight_pos: Optional[np.ndarray] = None
        self.flight_dir: Optional[np.ndarray] = None
        self.flight_scale: float = 1.0
        self.plume_level: float = 0.0

    def set_flight_pose(self, pos, direction, *, scale: float = 1.0, plume: float = 0.0):
        """Position and orient the rocket along a 3D velocity/thrust vector."""
        self.flight_pos = np.asarray(pos, float)[:3]
        d = np.asarray(direction, float)[:3]
        dn = float(np.linalg.norm(d))
        self.flight_dir = (d / dn) if dn > 1e-9 else np.array([0.0, 0.0, 1.0])
        self.flight_scale = float(scale)
        self.plume_level = float(max(0.0, plume))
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
            GL.glEnable(GL.GL_COLOR_MATERIAL)
            GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)

            # Warm studio key light + cool sky fill light
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [0.75, -0.85, 0.60, 0.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [1.0, 0.98, 0.94, 1.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPECULAR, [0.55, 0.58, 0.64, 1.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, [0.22, 0.24, 0.30, 1.0])

            GL.glLightfv(GL.GL_LIGHT1, GL.GL_POSITION, [-0.80, 0.65, 0.35, 0.0])
            GL.glLightfv(GL.GL_LIGHT1, GL.GL_DIFFUSE, [0.32, 0.42, 0.58, 1.0])
            GL.glLightfv(GL.GL_LIGHT1, GL.GL_SPECULAR, [0.15, 0.20, 0.28, 1.0])
            GL.glLightfv(GL.GL_LIGHT1, GL.GL_AMBIENT, [0.05, 0.07, 0.12, 1.0])

            GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, [0.38, 0.40, 0.45, 1.0])
            GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 42.0)

            GL.glPushMatrix()
            if self.flight_pos is not None:
                GL.glTranslatef(float(self.flight_pos[0]), float(self.flight_pos[1]), float(self.flight_pos[2]))
                d = self.flight_dir if self.flight_dir is not None else np.array([0.0, 0.0, 1.0])
                cz = float(np.clip(d[2], -1.0, 1.0))
                ang = math.degrees(math.acos(cz))
                ax, ay = -float(d[1]), float(d[0])
                if math.hypot(ax, ay) > 1e-7:
                    GL.glRotatef(ang, ax, ay, 0.0)
                elif cz < 0.0:
                    GL.glRotatef(180.0, 1.0, 0.0, 0.0)
                sc = self.flight_scale
                GL.glScalef(sc, sc, sc)
            else:
                GL.glTranslatef(self.offset_x, self.offset_y, 0.0)
            GL.glRotatef(self.spin_deg, 0.0, 0.0, 1.0)
            self._paint_vehicle()
            if self.plume_level > 0.01:
                self._paint_plume()
            GL.glPopMatrix()
        finally:
            _pop_item_matrices(pushed)
            GL.glPopAttrib()

    def _paint_plume(self):
        """Volumetric multi-layer rocket exhaust plume with glowing Mach shock diamonds along -Z."""
        GL.glDisable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
        GL.glDepthMask(GL.GL_FALSE)
        try:
            r0 = max(1.3, 0.46 * self.fairing_diam_m)
            L_out = self.height_m * (0.48 + 0.62 * min(self.plume_level, 1.5))
            L_in = L_out * 0.56
            # Outer soft atmospheric exhaust glow cone
            _draw_frustum(-L_out * 1.18, 0.0, r0 * 0.35, r0 * 1.38, (1.0, 0.38, 0.08), alpha=0.34, n_seg=24)
            # Mid fiery orange-gold flame
            _draw_frustum(-L_out * 0.82, 0.0, 0.08, r0 * 0.94, (1.0, 0.70, 0.20), alpha=0.72, n_seg=20)
            # White-hot inner supersonic core
            _draw_frustum(-L_in, 0.0, 0.05, r0 * 0.52, (1.0, 0.97, 0.86), alpha=0.92, n_seg=18)
            # 4 glowing Mach shock-diamond nodes inside the exhaust plume!
            for k in range(4):
                z_d = -L_in * (0.18 + 0.21 * k)
                r_d = r0 * (0.44 - 0.07 * k)
                h_d = L_in * 0.075
                _draw_frustum(z_d - h_d, z_d, 0.04, r_d, (1.0, 0.98, 0.92), alpha=0.90, n_seg=14)
                _draw_frustum(z_d, z_d + h_d, r_d, 0.04, (1.0, 0.95, 0.80), alpha=0.90, n_seg=14)
        finally:
            GL.glDepthMask(GL.GL_TRUE)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glEnable(GL.GL_LIGHTING)

    def _draw_fairing_and_payload(self, z_paf: float, r_core: float, r_fair: float,
                                  h_cyl: float, h_tot: float, fair_col: tuple[float, float, float]):
        """Draw boat-tail, optional interior stowed spacecraft (in cutaway mode), and fairing."""
        z_cyl0 = z_paf
        z_cyl1 = z_paf + max(0.5, h_cyl)
        z_tip = z_paf + max(h_tot, h_cyl + 1.0)
        # Boat-tail transition from core radius to fairing radius
        if abs(r_fair - r_core) > 0.05:
            bt_h = min(1.8, max(0.4, abs(r_fair - r_core) * 1.4))
            _draw_frustum(z_paf - bt_h, z_paf, r_core, r_fair, fair_col, n_seg=32)

        if self.cutaway and self.payload_diam_m > 0.05 and self.payload_height_m > 0.05:
            # Draw stowed spacecraft inside PAF before translucent fairing!
            rp = 0.5 * self.payload_diam_m
            hp = self.payload_height_m
            pcol = (0.80, 0.64, 0.28) if self.payload_fits else (0.98, 0.28, 0.30)
            # Payload Attach Fitting (PAF) cone
            _draw_frustum(z_paf, z_paf + 0.5, r_core * 0.72, rp * 0.85, (0.45, 0.48, 0.54), n_seg=24)
            # Stowed spacecraft bus + stowed solar array panels + dish
            _draw_frustum(z_paf + 0.45, z_paf + hp * 0.88, rp * 0.86, rp * 0.86, pcol, n_seg=24, cap_top=True, cap_bottom=True)
            _draw_frustum(z_paf + hp * 0.88, z_paf + hp, rp * 0.72, rp * 0.35, (0.85, 0.76, 0.40), n_seg=20, cap_top=True)
            for sgn in (-1.0, 1.0):
                _draw_box(sgn * rp * 0.92, 0.0, z_paf + 0.48 * hp, rp * 0.14, rp * 1.05, hp * 0.65, (0.10, 0.16, 0.34))

            # Translucent glass-blue fairing shell + subtle structural ring outlines
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            glass_col = (0.48, 0.78, 1.0)
            _draw_frustum(z_cyl0, z_cyl1, r_fair, r_fair, glass_col, alpha=0.28, n_seg=36)
            _draw_ogive(z_cyl1, z_tip, r_fair, glass_col, alpha=0.28, n_rings=12, n_seg=36)
            GL.glDisable(GL.GL_LIGHTING)
            GL.glLineWidth(1.4)
            GL.glColor4f(0.62, 0.86, 1.0, 0.65)
            th = np.linspace(0.0, 2.0 * math.pi, 37)
            for zr in (z_cyl0, z_cyl1):
                GL.glBegin(GL.GL_LINE_LOOP)
                for c, s in zip(np.cos(th), np.sin(th)):
                    GL.glVertex3f(float(r_fair * c), float(r_fair * s), float(zr))
                GL.glEnd()
            GL.glEnable(GL.GL_LIGHTING)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)
        else:
            _draw_frustum(z_cyl0, z_cyl1, r_fair, r_fair, fair_col, n_seg=36, cap_bottom=True)
            _draw_ogive(z_cyl1, z_tip, r_fair, fair_col, n_rings=12, n_seg=36)

    def _paint_vehicle(self):
        H = self.height_m
        fam = self.family
        WHITE = (0.93, 0.94, 0.96)
        OFFWHITE = (0.86, 0.88, 0.91)
        CARBON = (0.11, 0.12, 0.15)
        DARK = (0.18, 0.20, 0.24)
        STEEL = (0.76, 0.79, 0.84)
        ORANGE = (0.84, 0.42, 0.16)
        RUST = (0.78, 0.38, 0.15)
        BLUE = (0.15, 0.38, 0.78)
        RED = (0.78, 0.16, 0.18)
        GOLD = (0.82, 0.68, 0.32)

        r_fair = max(0.6, 0.55 * self.fairing_diam_m)
        h_fair_tot = max(2.2, self.fairing_total_h_m * 1.08)
        h_fair_cyl = max(0.8, self.fairing_cyl_h_m * 1.04)

        if fam == "electron":
            r = 0.60
            z_noz = 0.7
            _draw_nozzle_cluster(z_noz, 0.0, r, 9)
            _draw_textured_cylinder(z_noz, 12.1, r, fam, n_seg=28)
            _draw_frustum(12.1, 13.0, r * 1.01, r * 1.01, (0.28, 0.30, 0.34), n_seg=28)
            _draw_frustum(13.0, 15.5, r, r, CARBON, n_seg=28)
            _draw_frustum(15.2, 15.6, r * 1.01, r * 1.01, RED, n_seg=28)
            self._draw_fairing_and_payload(15.5, r, 0.62, 1.2, 2.5, CARBON)

        elif fam == "vega":
            r1, r2, r3 = 1.70, 1.50, 1.25
            _draw_nozzle_cluster(1.6, 0.0, r1, 1)
            _draw_frustum(1.6, 13.5, r1, r1, WHITE, n_seg=32)
            _draw_frustum(13.5, 15.0, r1, r2, DARK, n_seg=32)
            _draw_frustum(15.0, 22.0, r2, r2, WHITE, n_seg=32)
            _draw_frustum(22.0, 23.2, r2, r3, BLUE, n_seg=32)
            _draw_frustum(23.2, 27.0, r3, r3, OFFWHITE, n_seg=32)
            self._draw_fairing_and_payload(27.0, r3, 1.65, 3.6, 8.0, WHITE)

        elif fam == "neutron":
            # Iconic wide tapered carbon-composite conical booster
            _draw_nozzle_cluster(1.8, 0.0, 3.3, 9)
            _draw_frustum(1.8, 30.0, 3.50, 2.35, CARBON, n_seg=36, cap_bottom=True)
            _draw_frustum(10.0, 11.2, 3.16, 3.12, (0.26, 0.28, 0.33), n_seg=36)
            _draw_landing_legs(0.6, 7.5, 3.45, n_legs=4, color=(0.20, 0.22, 0.26))
            _draw_frustum(30.0, 32.0, 2.35, 2.45, (0.22, 0.24, 0.28), n_seg=36)
            self._draw_fairing_and_payload(32.0, 2.45, 2.50, 4.8, 11.0, (0.16, 0.18, 0.22))

        elif fam in ("ariane62", "ariane64"):
            r_c = 2.70
            z_noz = 2.6
            _draw_nozzle_cluster(z_noz, 0.0, r_c, 1)
            _draw_textured_cylinder(z_noz, 31.0, r_c, fam, n_seg=36)
            _draw_frustum(31.0, 33.0, r_c, r_c, BLUE, n_seg=36)
            _draw_frustum(33.0, 42.5, r_c, r_c, WHITE, n_seg=36)
            _draw_frustum(42.5, 43.4, r_c * 1.005, r_c * 1.005, DARK, n_seg=36)
            n_srb = 4 if fam == "ariane64" else 2
            ang0 = math.pi / 4.0 if n_srb == 4 else 0.0
            for k in range(n_srb):
                a = ang0 + 2.0 * math.pi * k / n_srb
                d = r_c + 1.85
                _draw_srb(d * math.cos(a), d * math.sin(a), 1.6, 13.5, 3.6, 1.70, WHITE, BLUE, n_bands=2)
            self._draw_fairing_and_payload(43.4, r_c, 2.70, h_fair_cyl, min(H - 43.4, h_fair_tot), WHITE)

        elif fam in ("falcon9_asds", "falcon9_exp"):
            r_c = 1.85
            reuse = (fam == "falcon9_asds")
            _draw_nozzle_cluster(2.2, 0.0, r_c, 9)
            _draw_frustum(2.0, 3.8, r_c * 1.03, r_c * 1.01, CARBON, n_seg=36, cap_bottom=True)  # Octaweb skirt
            _draw_textured_cylinder(3.8, 42.5, r_c, fam, n_seg=40)
            _draw_box(r_c * 1.02, 0.0, 23.0, 0.22, 0.34, 38.0, OFFWHITE)  # vertical LOX raceway cable conduit
            _draw_frustum(42.5, 47.0, r_c * 1.005, r_c * 1.005, CARBON, n_seg=40)  # carbon-fiber interstage
            _draw_frustum(46.8, 47.2, r_c * 1.02, r_c * 1.02, STEEL, n_seg=40)  # stage separation collar
            _draw_frustum(47.0, 57.0, r_c, r_c, WHITE, n_seg=40)
            if reuse:
                _draw_landing_legs(1.8, 9.6, r_c, n_legs=4, color=CARBON)
                _draw_grid_fins(42.0, r_c, 1.40, 1.72, n_fins=4)
            self._draw_fairing_and_payload(57.0, r_c, 2.60, 6.8, 13.0, WHITE)

        elif fam in ("falcon_heavy_reuse", "falcon_heavy_exp"):
            r_c = 1.85
            reuse = (fam == "falcon_heavy_reuse")
            # Center core
            _draw_nozzle_cluster(2.0, 0.0, r_c, 9)
            _draw_textured_cylinder(2.0, 42.5, r_c, fam, n_seg=36)
            _draw_frustum(42.5, 47.0, r_c, r_c, CARBON, n_seg=36)
            _draw_frustum(47.0, 57.0, r_c, r_c, WHITE, n_seg=36)
            # 2 Full-height side boosters
            sep = r_c * 2.28
            for sgn in (-1.0, 1.0):
                ox = sgn * sep
                _draw_nozzle_cluster(2.0, 0.0, r_c, 9, ox=ox)
                _draw_frustum(2.0, 42.5, r_c, r_c, WHITE, n_seg=32, cap_bottom=True, ox=ox)
                _draw_ogive(42.5, 48.2, r_c, WHITE, n_rings=10, n_seg=32, ox=ox)
                # Structural cross-beams attaching booster to center core
                _draw_box(0.5 * ox, 0.0, 41.2, abs(ox) - 1.5 * r_c, 0.55, 0.65, DARK)
                _draw_box(0.5 * ox, 0.0, 4.5, abs(ox) - 1.5 * r_c, 0.55, 0.65, DARK)
                if reuse:
                    _draw_landing_legs(1.8, 9.2, r_c, n_legs=4, ox=ox, color=CARBON)
                    _draw_grid_fins(42.0, r_c, 1.35, 1.65, n_fins=4, ox=ox)
            self._draw_fairing_and_payload(57.0, r_c, 2.60, 6.8, 13.0, WHITE)

        elif fam == "h3":
            r_c = 2.60
            _draw_nozzle_cluster(2.4, 0.0, r_c, 3)
            _draw_frustum(2.4, 37.5, r_c, r_c, RUST, n_seg=36, cap_bottom=True)
            _draw_frustum(37.5, 39.2, r_c, r_c, DARK, n_seg=36)
            _draw_frustum(39.2, 48.0, r_c, r_c, WHITE, n_seg=36)
            _draw_frustum(46.0, 47.0, r_c * 1.01, r_c * 1.01, RED, n_seg=36)
            for k in range(4):
                a = math.pi / 4.0 + 0.5 * math.pi * k
                d = r_c + 1.45
                _draw_srb(d * math.cos(a), d * math.sin(a), 1.4, 12.2, 3.0, 1.25, WHITE, RED, n_bands=2)
            self._draw_fairing_and_payload(48.0, r_c, 2.62, 7.2, 15.0, WHITE)

        elif fam in ("vulcan2", "vulcan4", "vulcan6"):
            r_c = 2.70
            _draw_nozzle_cluster(2.6, 0.0, r_c, 2)
            _draw_frustum(2.6, 6.5, r_c, r_c, CARBON, n_seg=36, cap_bottom=True)
            _draw_textured_cylinder(6.5, 34.0, r_c, fam, n_seg=36)
            _draw_frustum(28.0, 30.2, r_c * 1.01, r_c * 1.01, RED, n_seg=36)
            _draw_frustum(34.0, 43.0, r_c, r_c, STEEL, n_seg=36)  # Centaur V metallic tank
            n_srb = int(fam[-1])
            for k in range(n_srb):
                a = 2.0 * math.pi * k / n_srb
                d = r_c + 0.98
                _draw_srb(d * math.cos(a), d * math.sin(a), 1.5, 19.5, 2.6, 0.82, WHITE, RED, n_bands=2)
            self._draw_fairing_and_payload(43.0, r_c, 2.70, min(h_fair_cyl, 12.0), min(H - 43.0, h_fair_tot), WHITE)

        elif fam == "ariane5":                                    # core 5.4 m, two boosters 3.05 m
            r_c = 2.70
            _draw_nozzle_cluster(2.2, 0.0, 1.6, 1)
            _draw_textured_cylinder(2.2, 30.5, r_c, fam, n_seg=36)
            _draw_frustum(30.5, 36.0, r_c, r_c, OFFWHITE, n_seg=36)
            for sgn in (-1.0, 1.0):
                _draw_srb(0.0, sgn * (r_c + 1.65), 1.6, 26.0, 4.0, 1.52, WHITE, BLUE, n_bands=1)
            self._draw_fairing_and_payload(36.0, r_c, 2.70, 9.0, 17.0, WHITE)

        elif fam in ("atlas401", "atlas551"):                     # core 3.81 m, Centaur 3.05 m
            r_c, COPPER = 1.905, (0.72, 0.46, 0.27)
            _draw_nozzle_cluster(2.0, 0.0, r_c, 2)
            _draw_textured_cylinder(2.0, 32.5, r_c, fam, n_seg=36)
            if fam == "atlas401":
                _draw_frustum(32.5, 36.0, r_c, 1.53, OFFWHITE, n_seg=36)
                _draw_frustum(36.0, 45.0, 1.53, 1.53, STEEL, n_seg=36)
                self._draw_fairing_and_payload(45.0, 1.53, 2.10, 6.0, 12.3, WHITE)
            else:
                _draw_frustum(32.5, 38.0, r_c, r_c, COPPER, n_seg=36)
                for k in range(5):
                    a = 2.0 * math.pi * k / 5.0
                    _draw_srb((r_c + 0.88) * math.cos(a), (r_c + 0.88) * math.sin(a), 1.2, 17.0, 3.0, 0.79, WHITE, DARK, n_bands=1)
                self._draw_fairing_and_payload(41.5, r_c, 2.70, 11.0, 20.7, WHITE)
                _draw_frustum(38.0, 40.6, r_c, r_c, COPPER, n_seg=36)

        elif fam == "delta4h":                                    # three cores of 5.1 m
            r_c, FOAM = 2.55, (0.80, 0.43, 0.20)
            _draw_nozzle_cluster(3.0, 0.0, r_c, 1)
            _draw_textured_cylinder(3.0, 40.0, r_c, fam, n_seg=36)
            _draw_frustum(40.0, 52.5, r_c, r_c, OFFWHITE, n_seg=36)
            for sgn in (-1.0, 1.0):
                ox = sgn * r_c * 2.12
                _draw_nozzle_cluster(3.0, 0.0, r_c, 1, ox=ox)
                _draw_frustum(3.0, 37.0, r_c, r_c, FOAM, n_seg=32, cap_bottom=True, ox=ox)
                _draw_ogive(37.0, 43.5, r_c, WHITE, n_rings=10, n_seg=32, ox=ox)
            self._draw_fairing_and_payload(52.5, r_c, 2.57, 11.0, 19.1, WHITE)

        elif fam == "soyuz":                                      # core and four conical boosters
            GREY = (0.66, 0.69, 0.66)
            _draw_nozzle_cluster(1.4, 0.0, 1.1, 4)
            _draw_frustum(1.4, 18.0, 1.03, 1.03, GREY, n_seg=30, cap_bottom=True)
            _draw_frustum(18.0, 24.0, 1.03, 1.48, GREY, n_seg=30)
            _draw_frustum(24.0, 28.0, 1.48, 1.33, GREY, n_seg=30)
            _draw_frustum(28.0, 34.8, 1.33, 1.33, OFFWHITE, n_seg=30)
            for k in range(4):
                a = 0.5 * math.pi * k + 0.25 * math.pi
                ox, oy = 2.05 * math.cos(a), 2.05 * math.sin(a)
                _draw_nozzle_cluster(1.4, 0.0, 1.0, 4, ox=ox, oy=oy)
                _draw_frustum(1.4, 9.0, 1.34, 1.02, GREY, n_seg=24, cap_bottom=True, ox=ox, oy=oy)
                _draw_frustum(9.0, 19.5, 1.02, 0.10, GREY, n_seg=24, ox=0.88 * ox, oy=0.88 * oy)
            self._draw_fairing_and_payload(34.8, 1.33, 2.05, 5.4, 11.4, WHITE)

        elif fam == "titan3e":                                    # core and two solid boosters, 3.05 m each
            r_c = 1.525
            _draw_nozzle_cluster(2.0, 0.0, r_c, 2)
            _draw_textured_cylinder(2.0, 30.0, r_c, fam, n_seg=36)
            for sgn in (-1.0, 1.0):
                _draw_srb(sgn * 3.15, 0.0, 1.5, 22.6, 3.2, 1.525, WHITE, DARK, n_bands=2)
            self._draw_fairing_and_payload(31.0, r_c, 2.13, 11.0, 17.8, WHITE)

        elif fam == "new_glenn":
            r_c = 3.50
            _draw_nozzle_cluster(3.2, 0.0, r_c, 7)
            _draw_frustum(3.2, 11.0, r_c, r_c, CARBON, n_seg=40, cap_bottom=True)
            _draw_textured_cylinder(11.0, 58.0, r_c, fam, n_seg=40)
            _draw_frustum(11.0, 13.0, r_c * 1.01, r_c * 1.01, BLUE, n_seg=40)
            _draw_frustum(58.0, 62.0, r_c, r_c, CARBON, n_seg=40)
            _draw_frustum(62.0, 76.0, r_c, r_c, WHITE, n_seg=40)
            # Aerodynamic strakes & forward fins
            for sgn in (-1.0, 1.0):
                _draw_box(sgn * (r_c + 0.85), 0.0, 17.0, 1.8, 0.45, 16.0, CARBON)
            _draw_grid_fins(56.0, r_c, 1.8, 2.3, n_fins=4)
            _draw_landing_legs(2.5, 11.5, r_c, n_legs=6, color=CARBON)
            self._draw_fairing_and_payload(76.0, r_c, 3.50, 12.5, 22.0, WHITE)

        elif fam == "shuttle":
            # NASA Space Shuttle full stack (Orbiter + External Tank + twin SRBs) when bundled!
            from .nasa_meshes import draw_nasa_mesh, has_nasa_mesh
            if has_nasa_mesh("shuttle"):
                # NASA Space Shuttle (A).glb is the complete full stack lying along Y (ext=[0.95, 2.00, 0.68])
                # Rotate +90 deg around X so the stack stands upright along +Z with Orbiter facing camera!
                draw_nasa_mesh(
                    "shuttle",
                    scale=0.50 * H,
                    align_bottom_z0=False,
                    rot_x=90.0,
                    rot_z=-25.0,
                    offset=(0.0, 0.0, 0.50 * H),
                )
            else:
                GL.glPushMatrix()
                GL.glRotatef(148.0, 0.0, 0.0, 1.0)
                r_et = 4.20
                _draw_frustum(7.0, 44.8, r_et, r_et, ORANGE, n_seg=44, cap_bottom=True)
                _draw_ogive(44.8, 56.1, r_et, ORANGE, n_rings=16, n_seg=44, blunt=0.03, power=1.42)
                for sgn in (-1.0, 1.0):
                    _draw_srb(sgn * (r_et + 2.04), 0.0, 2.4, 36.4, 7.1, 1.85, WHITE, CARBON, n_bands=4)
                oy = r_et + 3.05
                _draw_textured_cylinder(9.2, 31.6, 2.58, "shuttle", n_seg=36, ox=0.0, oy=oy)
                _draw_ogive(31.6, 40.6, 2.58, WHITE, n_rings=12, n_seg=32, ox=0.0, oy=oy, blunt=0.14, power=1.28)
                GL.glPopMatrix()

        elif fam == "saturn_v":
            from .nasa_meshes import draw_nasa_mesh, has_nasa_mesh
            if has_nasa_mesh("saturn_v"):
                draw_nasa_mesh("saturn_v", scale=0.50 * H, align_bottom_z0=True)
            else:
                r_c = 5.05
                _draw_nozzle_cluster(3.5, 0.0, r_c, 5)
                _draw_frustum(3.5, 42.0, r_c, r_c, WHITE, n_seg=40, cap_bottom=True)
                _draw_frustum(42.0, 72.0, r_c, 3.3, WHITE, n_seg=40)
                _draw_ogive(72.0, H, 3.3, WHITE, n_rings=14, n_seg=36)

        elif fam == "sls":
            r_c = 4.20
            _draw_nozzle_cluster(3.4, 0.0, r_c, 4)
            _draw_frustum(3.4, 8.2, r_c, r_c, WHITE, n_seg=40, cap_bottom=True)  # engine section
            _draw_textured_cylinder(8.2, 65.0, r_c, fam, n_seg=40)  # iconic orange foam core + NASA livery!
            _draw_frustum(65.0, 69.5, r_c, 2.55, WHITE, n_seg=36)  # LVSA frustum
            _draw_frustum(69.5, 79.0, 2.55, 2.55, WHITE, n_seg=36)  # ICPS
            # 2 Massive 5-segment Solid Rocket Boosters
            for sgn in (-1.0, 1.0):
                _draw_srb(sgn * (r_c + 2.05), 0.0, 1.8, 45.5, 7.5, 1.85, WHITE, CARBON, n_bands=4)
            if self.cutaway and self.payload_diam_m > 0.05:
                self._draw_fairing_and_payload(79.0, 2.55, 4.20, 10.0, 19.0, WHITE)
            else:
                # Orion ESM + Crew Module + Launch Abort System (LAS) tower
                _draw_frustum(79.0, 84.5, 2.55, 2.55, (0.35, 0.40, 0.48), n_seg=32)  # European Service Module
                _draw_ogive(84.5, 88.2, 2.55, WHITE, n_rings=8, n_seg=32, blunt=0.22, power=1.1)
                _draw_frustum(88.2, 96.2, 0.48, 0.36, WHITE, n_seg=20)  # LAS tower
                _draw_ogive(96.2, 98.0, 0.36, RED, n_rings=5, n_seg=20)

        elif fam == "starship":
            r_c = 4.50
            # Super Heavy Booster (71 m) — gleaming stainless steel
            _draw_nozzle_cluster(2.8, 0.0, r_c, 33)
            _draw_frustum(2.8, 69.0, r_c, r_c, STEEL, n_seg=44, cap_bottom=True)
            _draw_frustum(69.0, 71.2, r_c * 1.006, r_c * 1.006, CARBON, n_seg=44)  # hot-staging ring
            _draw_grid_fins(66.5, r_c, 2.2, 2.8, n_fins=4)
            # Starship Upper Stage (50 m) — stainless steel + black heatshield + 4 aero flaps
            _draw_frustum(71.2, 103.5, r_c, r_c, STEEL, n_seg=44)
            # Dark thermal protection tiles band on windward belly (-Y side)
            _draw_box(0.0, -r_c * 0.88, 92.0, r_c * 1.35, 0.95, 36.0, CARBON)
            for sgn in (-1.0, 1.0):
                _draw_aero_flap(72.5, 84.0, r_c, 4.2, sgn, color=CARBON)    # aft flaps
                _draw_aero_flap(106.0, 114.5, r_c * 0.72, 2.8, sgn, color=CARBON)  # forward flaps
            if self.cutaway and self.payload_diam_m > 0.05:
                self._draw_fairing_and_payload(103.5, r_c, r_c, 7.0, 17.5, STEEL)
            else:
                _draw_ogive(103.5, 121.0, r_c, STEEL, n_rings=14, n_seg=44, blunt=0.05, power=1.55)
        else:
            # Generic 2-stage fallback
            r_c = max(1.0, r_fair * 0.85)
            _draw_nozzle_cluster(2.0, 0.0, r_c, 4)
            _draw_frustum(2.0, H - h_fair_tot, r_c, r_c, WHITE, n_seg=32, cap_bottom=True)
            self._draw_fairing_and_payload(H - h_fair_tot, r_c, r_fair, h_fair_cyl, h_fair_tot, WHITE)


class GLLaunchPadItem(gl.GLGraphicsItem.GLGraphicsItem):
    """Concrete LC-39A launch pad pedestal, flame trench, NASA Mobile Launcher tower & height ruler [m]."""

    def __init__(self, width_m: float = 40.0, max_h_m: float = 125.0, show_tower: bool = True, parentItem=None):
        super().__init__(parentItem=parentItem)
        self.width_m = float(width_m)
        self.max_h_m = float(max_h_m)
        self.show_tower = bool(show_tower)

    def paint(self):
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        pushed = _push_item_matrices(self)
        try:
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_NORMALIZE)
            GL.glEnable(GL.GL_LIGHTING)
            GL.glEnable(GL.GL_LIGHT0)
            GL.glEnable(GL.GL_COLOR_MATERIAL)
            GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [0.7, -0.8, 0.7, 0.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [0.95, 0.94, 0.92, 1.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, [0.28, 0.30, 0.36, 1.0])

            w = self.width_m
            # Concrete launch pad deck + flame-trench channel
            _draw_box(0.0, 0.0, -1.2, w * 1.9, 34.0, 2.3, (0.24, 0.27, 0.32))
            _draw_box(0.0, 0.0, -0.02, 14.0, 12.0, 0.35, (0.12, 0.13, 0.16))  # flame trench opening
            # 4 Lightning protection masts around perimeter when showing single rocket
            if self.show_tower and w < 65.0:
                th = min(self.max_h_m * 0.92, 105.0)
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        _draw_frustum(0.0, th * 0.85, 0.45, 0.12, (0.62, 0.66, 0.72), n_seg=8, ox=sx * (w * 0.72), oy=sy * 12.5)
                # NASA Kennedy Space Center Mobile Launcher umbilical tower beside the rocket!
                from .nasa_meshes import draw_nasa_mesh, has_nasa_mesh
                if has_nasa_mesh("launch_pad"):
                    draw_nasa_mesh(
                        "launch_pad",
                        scale=min(self.max_h_m * 0.46, 52.0),
                        align_bottom_z0=True,
                        rot_z=-90.0,
                        offset=(-max(16.0, w * 0.48), 5.0, -0.05),
                    )

            # Subtle vertical height ruler lines behind rockets
            GL.glDisable(GL.GL_LIGHTING)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glLineWidth(1.0)
            GL.glBegin(GL.GL_LINES)
            GL.glColor4f(0.36, 0.52, 0.76, 0.28)
            y_back = 15.0
            for z in range(0, int(self.max_h_m) + 1, 20):
                GL.glVertex3f(-w, y_back, float(z))
                GL.glVertex3f(w, y_back, float(z))
            GL.glEnd()
        finally:
            _pop_item_matrices(pushed)
            GL.glPopAttrib()


class GLEarthLaunchPadItem(gl.GLGraphicsItem.GLGraphicsItem):
    """3D Launch Pad & NASA Mobile Launcher Tower anchored flush on Earth's rotating surface."""

    def __init__(self, scale_re: float = 0.048, parentItem=None):
        super().__init__(parentItem=parentItem)
        self.scale_re = float(scale_re)
        self.pos = np.array([1.0, 0.0, 0.0], dtype=float)
        self.basis = np.eye(3, dtype=float)  # columns = [East, North, Up]

    def set_pad_pose(self, pos, u_up, e_east=None, e_north=None):
        self.pos = np.asarray(pos, float)[:3]
        u = np.asarray(u_up, float)[:3]
        u /= max(float(np.linalg.norm(u)), 1e-9)
        if e_east is None:
            ee = np.cross(np.array([0.0, 0.0, 1.0]), u)
            if np.linalg.norm(ee) < 1e-6:
                ee = np.array([1.0, 0.0, 0.0])
            ee /= np.linalg.norm(ee)
        else:
            ee = np.asarray(e_east, float)[:3]
            ee /= max(float(np.linalg.norm(ee)), 1e-9)
        en = np.cross(u, ee) if e_north is None else np.asarray(e_north, float)[:3]
        en /= max(float(np.linalg.norm(en)), 1e-9)
        self.basis = np.column_stack([ee, en, u])
        self.update()

    def paint(self):
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        pushed = _push_item_matrices(self)
        try:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glEnable(GL.GL_NORMALIZE)
            GL.glEnable(GL.GL_LIGHTING)
            GL.glEnable(GL.GL_LIGHT0)
            GL.glEnable(GL.GL_COLOR_MATERIAL)
            GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [0.8, 0.5, 0.4, 0.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [1.0, 0.98, 0.94, 1.0])
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, [0.30, 0.34, 0.40, 1.0])

            GL.glPushMatrix()
            M = np.eye(4, dtype=np.float32)
            M[:3, :3] = self.basis
            M[:3, 3] = self.pos
            GL.glMultMatrixf(M.T.ravel())
            sc = self.scale_re
            GL.glScalef(sc, sc, sc)

            # Concrete octagonal launch pad deck + flame trench sitting flush on Earth's surface (z = 0..0.14)
            _draw_frustum(-0.04, 0.12, 0.92, 0.80, (0.38, 0.42, 0.48), n_seg=8, cap_top=True, cap_bottom=True)
            _draw_box(0.0, 0.0, 0.13, 0.36, 0.44, 0.04, (0.14, 0.15, 0.18))  # flame trench grate
            # 4 Lightning masts
            for sx in (-0.64, 0.64):
                for sy in (-0.64, 0.64):
                    _draw_frustum(0.12, 1.25, 0.028, 0.012, (0.78, 0.82, 0.88), n_seg=6, ox=sx, oy=sy)
            # NASA Mobile Launcher Tower standing beside the rocket (+X offset = 0.44)
            from .nasa_meshes import draw_nasa_mesh, has_nasa_mesh
            if has_nasa_mesh("launch_pad"):
                draw_nasa_mesh("launch_pad", scale=0.82, align_bottom_z0=True, offset=(0.44, 0.0, 0.12))
            else:
                _draw_box(0.45, 0.0, 0.85, 0.24, 0.24, 1.45, (0.68, 0.72, 0.78))
            GL.glPopMatrix()
        finally:
            _pop_item_matrices(pushed)
            GL.glPopAttrib()
