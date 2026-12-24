"""Textured OpenGL planetary, lunar, ring, atmosphere, and starfield items.

Built for ``pyqtgraph.opengl.GLViewWidget`` on OpenGL 2.1 Compatibility Profile
(macOS, Linux, Windows). Uses GLSL 1.20 shaders when available with automatic
fallback to fixed-function ``GL_TEXTURE_2D`` + ``GL_LIGHTING`` (and plain shaded
color if a texture is absent). Textures are decoded once on CPU via ``QImage``
and uploaded lazily per active ``QOpenGLContext``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph.opengl as gl
from pyqtgraph.opengl.GLGraphicsItem import GLGraphicsItem
from OpenGL import GL
from OpenGL.GL import shaders
from PySide6 import QtGui

TEXTURE_DIR = Path(__file__).resolve().parent.parent / "data" / "textures"

# Aliases mapping mission/SPICE names -> texture stem
_BODY_ALIASES = {
    "sun": "sun", "sol": "sun", "10": "sun",
    "mercury": "mercury", "mercury barycenter": "mercury",
    "venus": "venus", "venus barycenter": "venus",
    "earth": "earth", "earth barycenter": "earth", "terra": "earth", "399": "earth",
    "moon": "moon", "luna": "moon", "selene": "moon", "301": "moon",
    "mars": "mars", "mars barycenter": "mars",
    "jupiter": "jupiter", "jupiter barycenter": "jupiter",
    "saturn": "saturn", "saturn barycenter": "saturn",
    "uranus": "uranus", "uranus barycenter": "uranus",
    "neptune": "neptune", "neptune barycenter": "neptune",
    "ceres": "ceres",
    # dwarf planets and moons (texture used when present, fallback colour otherwise)
    "pluto": "pluto", "999": "pluto",
    "charon": "charon", "901": "charon",
    "io": "io", "501": "io",
    "europa": "europa", "502": "europa",
    "ganymede": "ganymede", "503": "ganymede",
    "callisto": "callisto", "504": "callisto",
    "mimas": "mimas", "601": "mimas",
    "enceladus": "enceladus", "602": "enceladus",
    "tethys": "tethys", "603": "tethys",
    "dione": "dione", "604": "dione",
    "rhea": "rhea", "605": "rhea",
    "titan": "titan", "606": "titan",
    "iapetus": "iapetus", "608": "iapetus",
    "miranda": "miranda", "705": "miranda",
    "ariel": "ariel", "701": "ariel",
    "umbriel": "umbriel", "702": "umbriel",
    "titania": "titania", "703": "titania",
    "oberon": "oberon", "704": "oberon",
    "triton": "triton", "801": "triton",
}

# Visual metadata: (fallback_rgb, atmo_rgb, atmo_strength, halo_scale, halo_alpha,
#                   spec_strength, flattening, emissive, ambient)
_BODY_STYLE: dict[str, dict] = {
    "sun":     dict(rgb=(255, 222, 128), atmo=(255, 175, 65),  as_=0.45, hsc=1.42, ha=0.58, spec=0.0,  flat=0.0,   em=1.0,  amb=1.0),
    "mercury": dict(rgb=(168, 162, 156), atmo=(170, 170, 180), as_=0.06, hsc=0.0,  ha=0.0,  spec=0.02, flat=0.0,   em=0.0,  amb=0.11),
    "venus":   dict(rgb=(232, 198, 138), atmo=(245, 206, 130), as_=0.40, hsc=1.05, ha=0.38, spec=0.04, flat=0.0,   em=0.0,  amb=0.14),
    "earth":   dict(rgb=(76, 138, 222),  atmo=(82, 168, 255),  as_=0.46, hsc=1.065, ha=0.52, spec=0.22, flat=0.003, em=0.0, amb=0.10),
    "moon":    dict(rgb=(196, 198, 204), atmo=(180, 192, 212), as_=0.08, hsc=0.0,  ha=0.0,  spec=0.02, flat=0.0,   em=0.0,  amb=0.12),
    "mars":    dict(rgb=(216, 118, 76),  atmo=(236, 146, 98),  as_=0.28, hsc=1.038, ha=0.26, spec=0.03, flat=0.006, em=0.0, amb=0.11),
    "jupiter": dict(rgb=(218, 186, 148), atmo=(220, 196, 165), as_=0.20, hsc=1.03, ha=0.18, spec=0.03, flat=0.065, em=0.0,  amb=0.13),
    "saturn":  dict(rgb=(228, 206, 158), atmo=(232, 212, 168), as_=0.18, hsc=1.03, ha=0.16, spec=0.03, flat=0.098, em=0.0,  amb=0.13),
    "uranus":  dict(rgb=(156, 218, 228), atmo=(165, 232, 244), as_=0.32, hsc=1.04, ha=0.26, spec=0.05, flat=0.023, em=0.0,  amb=0.14),
    "neptune": dict(rgb=(92, 136, 238),  atmo=(110, 162, 255), as_=0.36, hsc=1.04, ha=0.30, spec=0.05, flat=0.017, em=0.0,  amb=0.14),
    "ceres":   dict(rgb=(150, 148, 144), atmo=(160, 165, 175), as_=0.06, hsc=0.0,  ha=0.0,  spec=0.02, flat=0.07,  em=0.0,  amb=0.12),
    "pluto": dict(rgb=(206, 178, 150), atmo=(150, 170, 210), as_=0.1, hsc=1.02, ha=0.08, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "charon": dict(rgb=(150, 146, 144), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "io": dict(rgb=(226, 206, 110), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "europa": dict(rgb=(200, 190, 170), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "ganymede": dict(rgb=(150, 140, 128), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "callisto": dict(rgb=(100, 92, 84), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "mimas": dict(rgb=(190, 190, 190), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "enceladus": dict(rgb=(238, 240, 244), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "tethys": dict(rgb=(210, 210, 210), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "dione": dict(rgb=(200, 200, 200), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "rhea": dict(rgb=(196, 194, 190), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "titan": dict(rgb=(214, 168, 84), atmo=(232, 170, 80), as_=0.42, hsc=1.07, ha=0.4, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "iapetus": dict(rgb=(150, 136, 116), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "miranda": dict(rgb=(176, 176, 178), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "ariel": dict(rgb=(186, 184, 180), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "umbriel": dict(rgb=(118, 118, 120), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "titania": dict(rgb=(170, 164, 158), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "oberon": dict(rgb=(150, 142, 138), atmo=(170, 170, 180), as_=0.04, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
    "triton": dict(rgb=(206, 190, 186), atmo=(190, 200, 220), as_=0.06, hsc=0.0, ha=0.0, spec=0.02, flat=0.0, em=0.0, amb=0.12),
}


def canonical_body(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    s = str(name).strip().lower()
    if s in _BODY_ALIASES:
        return _BODY_ALIASES[s]
    # Handle strings like "Earth (LEO)" or "SUN/ECLIPJ2000"
    for sep in ("(", "/", "-", "_"):
        s = s.split(sep)[0].strip()
    return _BODY_ALIASES.get(s)


def has_texture(name: Optional[str]) -> bool:
    key = canonical_body(name)
    if not key:
        return False
    return (TEXTURE_DIR / f"{key}.jpg").is_file() or (TEXTURE_DIR / f"{key}.png").is_file()


# ---------------------------------------------------------------------------
# CPU image cache + per-GL-context texture & shader cache
# ---------------------------------------------------------------------------
_CPU_IMAGES: dict[str, Optional[tuple[int, int, bytes]]] = {}
_GL_TEX_CACHE: dict[tuple[int, str], int] = {}
_GL_PROG_CACHE: dict[tuple[int, str], Optional[int]] = {}
_SPHERE_MESH_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _load_cpu_image(stem: str) -> Optional[tuple[int, int, bytes]]:
    if stem in _CPU_IMAGES:
        return _CPU_IMAGES[stem]
    path = TEXTURE_DIR / f"{stem}.png"
    if not path.is_file():
        path = TEXTURE_DIR / f"{stem}.jpg"
    if not path.is_file():
        _CPU_IMAGES[stem] = None
        return None
    img = QtGui.QImage(str(path))
    if img.isNull():
        _CPU_IMAGES[stem] = None
        return None
    img = img.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    raw = bytes(img.constBits())
    res = (img.width(), img.height(), raw)
    _CPU_IMAGES[stem] = res
    return res


def _ctx_key() -> int:
    ctx = QtGui.QOpenGLContext.currentContext()
    if ctx is None:
        return 0
    try:
        import shiboken6
        return int(shiboken6.getCppPointer(ctx)[0])
    except Exception:
        return id(ctx)


def _get_gl_texture(stem: str, clamp_v: bool = True, clamp_u: bool = False) -> int:
    ck = _ctx_key()
    key = (ck, stem, bool(clamp_u), bool(clamp_v))
    if key in _GL_TEX_CACHE:
        return _GL_TEX_CACHE[key]
    data = _load_cpu_image(stem)
    if data is None:
        _GL_TEX_CACHE[key] = 0
        return 0
    w, h, raw = data
    tid = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE if clamp_u else GL.GL_REPEAT)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE if clamp_v else GL.GL_REPEAT)
    try:
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, raw)
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
    except Exception:
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, raw)
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    _GL_TEX_CACHE[key] = tid
    return tid


def _get_dummy_texture() -> int:
    ck = _ctx_key()
    key = (ck, "__dummy_black__")
    if key in _GL_TEX_CACHE:
        return _GL_TEX_CACHE[key]
    tid = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, 1, 1, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, b"\x00\x00\x00\xff")
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    _GL_TEX_CACHE[key] = tid
    return tid


def _push_item_matrices(item: GLGraphicsItem) -> bool:
    """Sync pyqtgraph 0.14 QMatrix4x4 stack into GL_PROJECTION / GL_MODELVIEW."""
    if not (hasattr(item, "projectionMatrix") and hasattr(item, "modelViewMatrix")):
        return False
    proj = item.projectionMatrix()
    mv = item.modelViewMatrix()
    GL.glMatrixMode(GL.GL_PROJECTION)
    GL.glPushMatrix()
    GL.glLoadMatrixf(np.asarray(proj.data(), dtype=np.float32))
    GL.glMatrixMode(GL.GL_MODELVIEW)
    GL.glPushMatrix()
    GL.glLoadMatrixf(np.asarray(mv.data(), dtype=np.float32))
    return True


def _pop_item_matrices(pushed: bool):
    if not pushed:
        return
    GL.glMatrixMode(GL.GL_PROJECTION)
    GL.glPopMatrix()
    GL.glMatrixMode(GL.GL_MODELVIEW)
    GL.glPopMatrix()


def _unit_uv_sphere(rows: int = 44, cols: int = 68):
    """Cached Z-up unit sphere with equirectangular UVs (north pole = +Z, v = 0)."""
    key = (rows, cols)
    if key in _SPHERE_MESH_CACHE:
        return _SPHERE_MESH_CACHE[key]
    v_lin = np.linspace(0.0, 1.0, rows + 1, dtype=np.float32)
    u_lin = np.linspace(0.0, 1.0, cols + 1, dtype=np.float32)
    vv, uu = np.meshgrid(v_lin, u_lin, indexing="ij")
    phi = (0.5 - vv) * math.pi          # +pi/2 (north) -> -pi/2 (south)
    lam = (uu - 0.5) * (2.0 * math.pi)  # -pi -> +pi (u=0.5 is Greenwich +X)
    cp = np.cos(phi)
    x = cp * np.cos(lam)
    y = cp * np.sin(lam)
    z = np.sin(phi)
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    norms = verts.copy()
    uvs = np.stack([uu, vv], axis=-1).reshape(-1, 2).astype(np.float32)
    stride = cols + 1
    r_idx = np.arange(rows, dtype=np.uint32)[:, None]
    c_idx = np.arange(cols, dtype=np.uint32)[None, :]
    a = r_idx * stride + c_idx
    b = a + stride
    c = b + 1
    d = a + 1
    # CCW outward winding
    idx = np.stack([a, b, c, a, c, d], axis=-1).reshape(-1).astype(np.uint32)
    res = (np.ascontiguousarray(verts), np.ascontiguousarray(norms),
           np.ascontiguousarray(uvs), np.ascontiguousarray(idx))
    _SPHERE_MESH_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# GLSL 1.20 shaders (OpenGL 2.1 compatible)
# ---------------------------------------------------------------------------
_PLANET_VS = """
#version 120
varying vec3 v_norm;
varying vec3 v_pos_eye;
varying vec2 v_uv;
void main() {
    v_uv = gl_MultiTexCoord0.xy;
    v_norm = normalize(gl_NormalMatrix * gl_Normal);
    vec4 pe = gl_ModelViewMatrix * gl_Vertex;
    v_pos_eye = pe.xyz;
    gl_Position = gl_ProjectionMatrix * pe;
}
"""

_PLANET_FS = """
#version 120
uniform sampler2D u_day;
uniform sampler2D u_night;
uniform sampler2D u_clouds;
uniform int u_has_day;
uniform int u_has_night;
uniform int u_has_clouds;
uniform vec3 u_base_color;
uniform vec3 u_sun_eye;
uniform vec3 u_atmo_color;
uniform float u_atmo_strength;
uniform float u_spec_strength;
uniform float u_emissive;
uniform float u_ambient;
uniform int u_lighting_mode;
varying vec3 v_norm;
varying vec3 v_pos_eye;
varying vec2 v_uv;

void main() {
    vec3 N = normalize(v_norm);
    vec3 V = normalize(-v_pos_eye);
    vec3 L = normalize(u_sun_eye);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float ndotl = dot(N, L);

    vec3 albedo = u_has_day > 0 ? texture2D(u_day, v_uv).rgb : u_base_color;

    if (u_emissive > 0.5) {
        // Solar granulation + warm glowing limb
        float rim = pow(1.0 - ndotv, 2.2);
        vec3 col = albedo * 1.18 + vec3(1.0, 0.72, 0.28) * rim * 0.65;
        gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
        return;
    }

    float diff = max(ndotl, 0.0);
    // Lighting mode: 0 = Day/Night Terminator, 1 = Full Day, 2 = Full Night (City Lights)
    float day_mask = smoothstep(-0.14, 0.22, ndotl);
    float lit = u_ambient + (1.0 - u_ambient) * pow(diff, 0.88);
    if (u_lighting_mode == 1) {
        day_mask = 1.0;
        lit = 0.72 + 0.28 * pow(max(ndotv, 0.0), 0.55);
    } else if (u_lighting_mode == 2) {
        day_mask = 0.0;
        lit = 0.08 + 0.05 * max(ndotv, 0.0);
    }

    // Subtle ocean specular highlight (Earth: blue-dominant, low-red pixels)
    vec3 spec = vec3(0.0);
    if (u_spec_strength > 0.001 && (diff > 0.0 || u_lighting_mode == 1)) {
        float ocean = smoothstep(0.02, 0.14, albedo.b - max(albedo.r * 1.12, albedo.g * 0.96));
        vec3 H = normalize(L + V);
        float sh = pow(max(dot(N, H), 0.0), 28.0);
        spec = vec3(0.85, 0.93, 1.0) * sh * u_spec_strength * ocean;
    }

    vec3 col = albedo * lit + spec;

    // Optional cloud layer (Earth)
    if (u_has_clouds > 0) {
        float cl = texture2D(u_clouds, v_uv).r;
        float cl_alpha = smoothstep(0.18, 0.85, cl) * (u_lighting_mode == 2 ? 0.18 : 0.62);
        float cl_lit = u_lighting_mode == 1 ? 0.94 : (u_lighting_mode == 2 ? 0.12 : (u_ambient * 0.9 + (1.0 - u_ambient * 0.9) * max(ndotl * 0.95 + 0.05, 0.0)));
        vec3 cl_col = vec3(0.95, 0.97, 1.0) * cl_lit;
        col = mix(col, cl_col, cl_alpha);
    }

    // Optional city lights on the night side (Earth)
    if (u_has_night > 0 && u_lighting_mode != 1) {
        vec3 nt = texture2D(u_night, v_uv).rgb;
        float night_mask = (1.0 - day_mask);
        float boost = u_lighting_mode == 2 ? 1.85 : 1.45;
        col += nt * night_mask * night_mask * boost;
    }

    // Subtle atmospheric Rayleigh Fresnel rim (stronger on sunlit limb)
    float fres = pow(1.0 - ndotv, 2.8);
    float sun_wrap = clamp(ndotl * 0.55 + 0.58, 0.18, 1.15);
    col += u_atmo_color * fres * u_atmo_strength * sun_wrap;

    // Warm sunset tint right along Earth-like terminator
    if (u_atmo_strength > 0.35) {
        float term = exp(-ndotl * ndotl * 28.0);
        col += vec3(0.16, 0.06, 0.02) * term * (1.0 - ndotv * 0.5);
    }

    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

_HALO_VS = """
#version 120
varying vec3 v_norm;
varying vec3 v_pos_eye;
void main() {
    v_norm = normalize(gl_NormalMatrix * gl_Normal);
    vec4 pe = gl_ModelViewMatrix * gl_Vertex;
    v_pos_eye = pe.xyz;
    gl_Position = gl_ProjectionMatrix * pe;
}
"""

_HALO_FS = """
#version 120
uniform vec3 u_color;
uniform vec3 u_sun_eye;
uniform float u_alpha;
uniform float u_power;
uniform float u_peak;
uniform float u_emissive;
varying vec3 v_norm;
varying vec3 v_pos_eye;
void main() {
    vec3 N = normalize(v_norm);
    vec3 V = normalize(-v_pos_eye);
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    // Peaks cleanly right along the planet's limb (ndotv = u_peak) and fades to 0 at halo outer edge
    float t = clamp(ndotv / max(u_peak, 0.15), 0.0, 1.0);
    float rim = pow(t, u_power);
    float wrap = u_emissive > 0.5 ? 1.0 : clamp(dot(-N, normalize(u_sun_eye)) * 0.65 + 0.55, 0.14, 1.0);
    gl_FragColor = vec4(u_color, rim * u_alpha * wrap);
}
"""


def _get_program(name: str, vs_src: str, fs_src: str) -> Optional[int]:
    key = (_ctx_key(), name)
    if key in _GL_PROG_CACHE:
        return _GL_PROG_CACHE[key]
    try:
        vs = shaders.compileShader(vs_src, GL.GL_VERTEX_SHADER)
        fs = shaders.compileShader(fs_src, GL.GL_FRAGMENT_SHADER)
        prog = int(shaders.compileProgram(vs, fs, validate=False))
        _GL_PROG_CACHE[key] = prog
        return prog
    except Exception:
        _GL_PROG_CACHE[key] = None
        return None


def _draw_indexed_sphere(verts: np.ndarray, norms: np.ndarray, uvs: np.ndarray, idx: np.ndarray):
    GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
    GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
    GL.glClientActiveTexture(GL.GL_TEXTURE0)
    GL.glEnableClientState(GL.GL_TEXTURE_COORD_ARRAY)
    GL.glVertexPointer(3, GL.GL_FLOAT, 0, verts)
    GL.glNormalPointer(GL.GL_FLOAT, 0, norms)
    GL.glTexCoordPointer(2, GL.GL_FLOAT, 0, uvs)
    GL.glDrawElements(GL.GL_TRIANGLES, idx.size, GL.GL_UNSIGNED_INT, idx)
    GL.glDisableClientState(GL.GL_TEXTURE_COORD_ARRAY)
    GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
    GL.glDisableClientState(GL.GL_VERTEX_ARRAY)


# ---------------------------------------------------------------------------
# Public GLGraphicsItem classes
# ---------------------------------------------------------------------------
class GLPlanetItem(GLGraphicsItem):
    """Photo-textured celestial body with lighting, night lights, clouds, halo & rings."""

    def __init__(self, body: Optional[str] = None, radius: float = 1.0,
                 color: tuple[int, int, int] = (200, 200, 205),
                 sun_dir: tuple[float, float, float] = (0.76, 0.48, 0.32),
                 spin_deg: float = 0.0, rows: int = 44, cols: int = 68,
                 rings: Optional[bool] = None, parent=None):
        super().__init__(parent)
        self.body_key = canonical_body(body)
        self.radius = float(radius)
        self.spin_deg = float(spin_deg)
        self.rows = rows
        self.cols = cols
        sd = np.asarray(sun_dir, dtype=np.float32)
        n = float(np.linalg.norm(sd))
        self.sun_dir = sd / n if n > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

        style = _BODY_STYLE.get(self.body_key or "", {})
        rgb = style.get("rgb", color[:3])
        self.base_color = tuple(c / 255.0 for c in rgb)
        self.atmo_color = tuple(c / 255.0 for c in style.get("atmo", (140, 175, 225)))
        self.atmo_strength = float(style.get("as_", 0.08))
        self.halo_scale = float(style.get("hsc", 0.0))
        self.halo_alpha = float(style.get("ha", 0.0))
        self.spec_strength = float(style.get("spec", 0.03))
        self.flattening = float(style.get("flat", 0.0))
        self.emissive = float(style.get("em", 0.0))
        self.ambient = float(style.get("amb", 0.16))
        self.show_rings = (self.body_key == "saturn") if rings is None else bool(rings)
        self.lighting_mode = 0  # 0=terminator, 1=day, 2=night
        self.setGLOptions("opaque")

    def set_lighting_mode(self, mode: str | int):
        """Switch Earth lighting between 'terminator' (0), 'day' (1), and 'night' (2)."""
        if isinstance(mode, str):
            m = mode.strip().lower()
            self.lighting_mode = 1 if "day" == m or "light" in m else (2 if "night" in m else 0)
        else:
            self.lighting_mode = int(mode) % 3
        self.update()

    def set_sun_dir(self, sun_dir):
        sd = np.asarray(sun_dir, dtype=np.float32)
        n = float(np.linalg.norm(sd))
        if n > 1e-9:
            self.sun_dir = sd / n

    def _sun_in_eye_space(self) -> tuple[float, float, float]:
        # Current modelview rotation (upper-left 3x3) transforms world directions to eye space
        # (OpenGL returns column-major float[16], so mat[i, j] in numpy is M^T)
        mv = np.asarray(GL.glGetFloatv(GL.GL_MODELVIEW_MATRIX), dtype=np.float32).reshape(4, 4)
        rot = mv[:3, :3].T
        se = rot @ self.sun_dir
        n = float(np.linalg.norm(se))
        if n > 1e-9:
            se /= n
        return (float(se[0]), float(se[1]), float(se[2]))

    def paint(self):
        verts, norms, uvs, idx = _unit_uv_sphere(self.rows, self.cols)
        day_tid = _get_gl_texture(self.body_key) if self.body_key else 0
        night_tid = _get_gl_texture("earth_night") if self.body_key == "earth" else 0
        cloud_tid = _get_gl_texture("earth_clouds") if self.body_key == "earth" else 0
        prog = _get_program("planet", _PLANET_VS, _PLANET_FS)

        GL.glPushAttrib(GL.GL_ENABLE_BIT | GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT
                        | GL.GL_POLYGON_BIT | GL.GL_TEXTURE_BIT | GL.GL_LIGHTING_BIT)
        pushed_mat = _push_item_matrices(self)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)
        GL.glFrontFace(GL.GL_CCW)

        sun_eye = self._sun_in_eye_space()

        GL.glPushMatrix()
        if self.spin_deg != 0.0:
            GL.glRotatef(self.spin_deg, 0.0, 0.0, 1.0)
        rz = self.radius * (1.0 - self.flattening)
        GL.glScalef(self.radius, self.radius, rz)

        if prog is not None:
            dummy_tid = _get_dummy_texture()
            GL.glUseProgram(prog)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, day_tid or dummy_tid)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_day"), 0)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_has_day"), 1 if day_tid else 0)

            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, night_tid or dummy_tid)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_night"), 1)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_has_night"), 1 if night_tid else 0)

            GL.glActiveTexture(GL.GL_TEXTURE2)
            GL.glBindTexture(GL.GL_TEXTURE_2D, cloud_tid or dummy_tid)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_clouds"), 2)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_has_clouds"), 1 if cloud_tid else 0)

            GL.glUniform3f(GL.glGetUniformLocation(prog, "u_base_color"), *self.base_color)
            GL.glUniform3f(GL.glGetUniformLocation(prog, "u_sun_eye"), *sun_eye)
            GL.glUniform3f(GL.glGetUniformLocation(prog, "u_atmo_color"), *self.atmo_color)
            GL.glUniform1f(GL.glGetUniformLocation(prog, "u_atmo_strength"), self.atmo_strength)
            GL.glUniform1f(GL.glGetUniformLocation(prog, "u_spec_strength"), self.spec_strength)
            GL.glUniform1f(GL.glGetUniformLocation(prog, "u_emissive"), self.emissive)
            GL.glUniform1f(GL.glGetUniformLocation(prog, "u_ambient"), self.ambient)
            GL.glUniform1i(GL.glGetUniformLocation(prog, "u_lighting_mode"), int(getattr(self, "lighting_mode", 0)))

            _draw_indexed_sphere(verts, norms, uvs, idx)
            GL.glUseProgram(0)
            for unit in (GL.GL_TEXTURE2, GL.GL_TEXTURE1, GL.GL_TEXTURE0):
                GL.glActiveTexture(unit)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        else:
            # Fixed-function fallback
            if day_tid:
                GL.glEnable(GL.GL_TEXTURE_2D)
                GL.glBindTexture(GL.GL_TEXTURE_2D, day_tid)
                GL.glColor4f(1.0, 1.0, 1.0, 1.0)
            else:
                GL.glColor4f(*self.base_color, 1.0)
            if self.emissive < 0.5:
                GL.glEnable(GL.GL_LIGHTING)
                GL.glEnable(GL.GL_LIGHT0)
                GL.glEnable(GL.GL_COLOR_MATERIAL)
                GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (*self.sun_dir, 0.0))
                GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (1.0, 1.0, 1.0, 1.0))
                GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, (self.ambient, self.ambient, self.ambient, 1.0))
            _draw_indexed_sphere(verts, norms, uvs, idx)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

        GL.glPopMatrix()

        # Optional translucent outer atmosphere / solar corona (back-face additive shell)
        if self.halo_scale > 1.005 and self.halo_alpha > 0.01:
            hprog = _get_program("halo", _HALO_VS, _HALO_FS)
            if hprog is not None:
                GL.glEnable(GL.GL_BLEND)
                GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
                GL.glDepthMask(GL.GL_FALSE)
                GL.glEnable(GL.GL_CULL_FACE)
                GL.glCullFace(GL.GL_FRONT)
                GL.glPushMatrix()
                hr = self.radius * self.halo_scale
                GL.glScalef(hr, hr, hr * (1.0 - self.flattening))
                GL.glUseProgram(hprog)
                GL.glUniform3f(GL.glGetUniformLocation(hprog, "u_color"), *self.atmo_color)
                GL.glUniform3f(GL.glGetUniformLocation(hprog, "u_sun_eye"), *sun_eye)
                GL.glUniform1f(GL.glGetUniformLocation(hprog, "u_alpha"), self.halo_alpha)
                GL.glUniform1f(GL.glGetUniformLocation(hprog, "u_power"), 2.4 if self.emissive > 0.5 else 2.2)
                peak = math.sqrt(max(1e-3, 1.0 - 1.0 / (self.halo_scale * self.halo_scale)))
                GL.glUniform1f(GL.glGetUniformLocation(hprog, "u_peak"), peak)
                GL.glUniform1f(GL.glGetUniformLocation(hprog, "u_emissive"), self.emissive)
                # Flip normals inward for back-face shell
                _draw_indexed_sphere(verts, -norms, uvs, idx)
                GL.glUseProgram(0)
                GL.glPopMatrix()
                GL.glDepthMask(GL.GL_TRUE)
                GL.glCullFace(GL.GL_BACK)
                GL.glDisable(GL.GL_BLEND)

        # Optional planetary rings (Saturn)
        if self.show_rings:
            self._paint_rings()

        _pop_item_matrices(pushed_mat)
        GL.glPopAttrib()

    def _paint_rings(self):
        rtid = _get_gl_texture("saturn_ring", clamp_v=True, clamp_u=True)
        r_in = self.radius * 1.24
        r_out = self.radius * 2.38
        n_seg = 96
        th = np.linspace(0.0, 2.0 * math.pi, n_seg + 1, dtype=np.float32)
        ct, st = np.cos(th), np.sin(th)
        verts = np.empty((2 * (n_seg + 1), 3), dtype=np.float32)
        uvs = np.empty((2 * (n_seg + 1), 2), dtype=np.float32)
        verts[0::2, 0] = r_in * ct
        verts[0::2, 1] = r_in * st
        verts[0::2, 2] = 0.0
        verts[1::2, 0] = r_out * ct
        verts[1::2, 1] = r_out * st
        verts[1::2, 2] = 0.0
        uvs[0::2, 0] = 0.0
        uvs[0::2, 1] = 0.5
        uvs[1::2, 0] = 1.0
        uvs[1::2, 1] = 0.5

        GL.glPushAttrib(GL.GL_ENABLE_BIT | GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT | GL.GL_POLYGON_BIT)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)
        if rtid:
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBindTexture(GL.GL_TEXTURE_2D, rtid)
            GL.glColor4f(0.95, 0.90, 0.78, 0.88)
        else:
            GL.glColor4f(0.86, 0.78, 0.62, 0.62)

        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glClientActiveTexture(GL.GL_TEXTURE0)
        GL.glEnableClientState(GL.GL_TEXTURE_COORD_ARRAY)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, verts)
        GL.glTexCoordPointer(2, GL.GL_FLOAT, 0, uvs)
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, len(verts))
        GL.glDisableClientState(GL.GL_TEXTURE_COORD_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glPopAttrib()


class GLStarfieldItem(GLGraphicsItem):
    """Deep-space Milky Way sphere + subtle colored stars (drawn without depth write)."""

    def __init__(self, radius: float = 100.0, n_stars: int = 2000, brightness: float = 0.72, parent=None):
        super().__init__(parent)
        self.radius = float(radius)
        self.brightness = float(brightness)
        rng = np.random.default_rng(4207)
        u = rng.uniform(-1.0, 1.0, n_stars)
        phi = rng.uniform(0.0, 2.0 * math.pi, n_stars)
        s = np.sqrt(1.0 - u * u)
        self._star_dir = np.stack([s * np.cos(phi), s * np.sin(phi), u], axis=-1).astype(np.float32)
        # Realistic stellar color temperatures (O/B/A/F/G/K)
        palette = np.array([
            [0.68, 0.80, 1.00],
            [0.82, 0.89, 1.00],
            [0.98, 0.98, 1.00],
            [1.00, 0.96, 0.86],
            [1.00, 0.86, 0.68],
        ], dtype=np.float32)
        picks = rng.choice(len(palette), size=n_stars, p=[0.12, 0.22, 0.34, 0.20, 0.12])
        mag = np.power(rng.uniform(0.18, 1.0, n_stars), 1.9).astype(np.float32)
        cols = np.empty((n_stars, 4), dtype=np.float32)
        cols[:, :3] = palette[picks]
        cols[:, 3] = np.clip(0.28 + 0.70 * mag, 0.0, 1.0)
        self._star_col = np.ascontiguousarray(cols)
        self.setDepthValue(-1000)

    def paint(self):
        mw_tid = _get_gl_texture("milkyway")
        vw = self.view()
        dist = float(vw.opts.get("distance", self.radius)) if vw is not None else self.radius
        sky_r = max(dist * 28.0, 1e-3)
        center = vw.opts.get("center") if vw is not None else None

        GL.glPushAttrib(GL.GL_ENABLE_BIT | GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT
                        | GL.GL_POLYGON_BIT | GL.GL_TEXTURE_BIT | GL.GL_POINT_BIT)
        pushed_mat = _push_item_matrices(self)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

        GL.glPushMatrix()
        if center is not None:
            GL.glTranslatef(float(center.x()), float(center.y()), float(center.z()))

        # Subtle Milky Way skydome (inside-out sphere)
        if mw_tid:
            verts, norms, uvs, idx = _unit_uv_sphere(24, 40)
            GL.glPushMatrix()
            GL.glRotatef(60.0, 1.0, 0.2, 0.0)  # realistic galactic-plane tilt vs ecliptic
            GL.glScalef(sky_r, sky_r, sky_r)
            GL.glEnable(GL.GL_CULL_FACE)
            GL.glCullFace(GL.GL_FRONT)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBindTexture(GL.GL_TEXTURE_2D, mw_tid)
            b = self.brightness
            GL.glColor4f(b, b * 1.04, b * 1.12, 1.0)
            _draw_indexed_sphere(verts, norms, uvs, idx)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glPopMatrix()

        # Crisp colored star points
        GL.glPushMatrix()
        GL.glScalef(sky_r * 0.92, sky_r * 0.92, sky_r * 0.92)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glEnable(GL.GL_POINT_SMOOTH)
        GL.glPointSize(2.6)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_COLOR_ARRAY)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, self._star_dir)
        GL.glColorPointer(4, GL.GL_FLOAT, 0, self._star_col)
        GL.glDrawArrays(GL.GL_POINTS, 0, len(self._star_dir))
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glPopMatrix()

        GL.glPopMatrix()
        _pop_item_matrices(pushed_mat)
        GL.glPopAttrib()


# ---------------------------------------------------------------------------
# Minor Bodies (Asteroids, Irregular Moons, Comets) — real NASA/ESA/JAXA meshes
# ---------------------------------------------------------------------------
SHAPES_DIR = Path(__file__).resolve().parent.parent / "data" / "shapes"

# stem -> metadata: (display, kind, tax, rgb, roughness, crater_amp, mean_diam_km, mission, comet)
MINOR_BODY_CATALOG: dict[str, dict] = {
    "bennu":      dict(label="101955 Bennu", kind="NEO (Apollo)", tax="B-type", rgb=(104, 102, 100), rough=0.92, crat=0.28, diam_km=0.49, mission="NASA OSIRIS-REx", rot_hr=4.30),
    "ryugu":      dict(label="162173 Ryugu", kind="NEO (Apollo)", tax="Cg-type", rgb=(98, 96, 94),  rough=0.95, crat=0.30, diam_km=0.896, mission="JAXA Hayabusa2", rot_hr=7.63),
    "didymos":    dict(label="65803 Didymos", kind="NEO binary primary", tax="S-type", rgb=(152, 146, 134), rough=0.88, crat=0.20, diam_km=0.78, mission="NASA DART / ESA Hera", rot_hr=2.26),
    "dimorphos":  dict(label="Dimorphos (Didymos I)", kind="NEO binary moon", tax="S-type", rgb=(146, 141, 132), rough=0.94, crat=0.26, diam_km=0.16, mission="NASA DART / ESA Hera", rot_hr=11.37),
    "itokawa":    dict(label="25143 Itokawa", kind="NEO (Apollo)", tax="S-type", rgb=(162, 152, 136), rough=0.86, crat=0.18, diam_km=0.33, mission="JAXA Hayabusa", rot_hr=12.13),
    "eros":       dict(label="433 Eros", kind="NEO (Amor)", tax="S-type", rgb=(168, 154, 136), rough=0.85, crat=0.24, diam_km=16.84, mission="NASA NEAR Shoemaker", rot_hr=5.27),
    "67p":        dict(label="67P / Churyumov–Gerasimenko", kind="Jupiter-family comet", tax="D/Comet", rgb=(112, 106, 100), rough=0.96, crat=0.30, diam_km=3.4, mission="ESA Rosetta", rot_hr=12.40, comet=True),
    "vesta":      dict(label="4 Vesta", kind="Main-belt protoplanet", tax="V-type", rgb=(178, 174, 166), rough=0.76, crat=0.24, diam_km=525.4, mission="NASA Dawn", rot_hr=5.34),
    "psyche":     dict(label="16 Psyche", kind="Main-belt metallic", tax="M-type", rgb=(168, 170, 176), rough=0.58, crat=0.22, diam_km=222.0, mission="NASA Psyche", rot_hr=4.20),
    "phobos":     dict(label="Phobos (Mars I)", kind="Martian moon", tax="D-type", rgb=(138, 126, 114), rough=0.90, crat=0.28, diam_km=22.5, mission="Viking / Mars Express / MMX", rot_hr=7.65),
    "deimos":     dict(label="Deimos (Mars II)", kind="Martian moon", tax="D-type", rgb=(148, 138, 126), rough=0.82, crat=0.16, diam_km=12.4, mission="Viking / MRO / Hope", rot_hr=30.30),
    "lutetia":    dict(label="21 Lutetia", kind="Main-belt planetesimal", tax="M/C-type", rgb=(152, 150, 146), rough=0.84, crat=0.25, diam_km=98.0, mission="ESA Rosetta", rot_hr=8.17),
    "steins":     dict(label="2867 Steins", kind="Main-belt (diamond)", tax="E-type", rgb=(188, 184, 174), rough=0.78, crat=0.22, diam_km=5.3, mission="ESA Rosetta", rot_hr=6.05),
    "kleopatra":  dict(label="216 Kleopatra", kind="Main-belt (dog-bone)", tax="M-type", rgb=(164, 160, 156), rough=0.68, crat=0.20, diam_km=135.0, mission="Arecibo radar / VLT", rot_hr=5.39),
    "toutatis":   dict(label="4179 Toutatis", kind="NEO (Apollo, tumbler)", tax="S-type", rgb=(160, 148, 132), rough=0.86, crat=0.22, diam_km=2.45, mission="Chang'e 2 / Goldstone radar", rot_hr=176.0),
    "geographos": dict(label="1620 Geographos", kind="NEO (elongated)", tax="S-type", rgb=(158, 146, 130), rough=0.85, crat=0.20, diam_km=2.56, mission="Goldstone radar", rot_hr=5.22),
    "golevka":    dict(label="6489 Golevka", kind="NEO (angular)", tax="Q-type", rgb=(164, 160, 152), rough=0.88, crat=0.24, diam_km=0.53, mission="Goldstone radar", rot_hr=6.03),
    "mithra":     dict(label="4486 Mithra", kind="NEO (contact binary)", tax="S-type", rgb=(152, 142, 130), rough=0.88, crat=0.22, diam_km=1.85, mission="Arecibo radar", rot_hr=67.5),
    "castalia":   dict(label="4769 Castalia", kind="NEO (contact binary)", tax="S-type", rgb=(156, 148, 138), rough=0.86, crat=0.20, diam_km=1.40, mission="Arecibo radar", rot_hr=4.09),
}

_MINOR_ALIASES: dict[str, str] = {
    "67p": "67p", "churyumov": "67p", "churyumov-gerasimenko": "67p", "67p/churyumov-gerasimenko": "67p",
    "101955": "bennu", "1999 rq36": "bennu", "rq36": "bennu",
    "162173": "ryugu", "1999 ju3": "ryugu",
    "65803": "didymos", "didymos a": "didymos",
    "dimorphos": "dimorphos", "didymos b": "dimorphos", "didymoon": "dimorphos",
    "25143": "itokawa", "433": "eros", "4": "vesta", "16": "psyche",
    "21": "lutetia", "2867": "steins", "216": "kleopatra",
    "4179": "toutatis", "1620": "geographos", "6489": "golevka",
    "4486": "mithra", "4769": "castalia",
}
for _k in MINOR_BODY_CATALOG:
    _MINOR_ALIASES[_k] = _k

# Procedural fallback profiles for famous NEOs without spacecraft shape models yet
_PROC_MINOR_PROFILES: dict[str, dict] = {
    "apophis":     dict(label="99942 Apophis (radar-style)", kind="NEO (Aten, 2029 flyby)", tax="Sq-type", rgb=(158, 149, 136), axes=(1.0, 0.72, 0.58), bilobe=0.28, diam_km=0.37, mission="OSIRIS-APEX / ESA Ramses (2029)"),
    "kamo'oalewa": dict(label="469219 Kamo'oalewa (est.)", kind="Earth quasi-satellite", tax="S/Lunar", rgb=(156, 152, 148), axes=(1.0, 0.56, 0.44), bilobe=0.10, diam_km=0.05, mission="Tianwen-2"),
    "1998 ky26":   dict(label="1998 KY26 (est.)", kind="NEO fast rotator", tax="X/C-type", rgb=(106, 108, 112), axes=(1.0, 0.92, 0.84), bilobe=0.04, diam_km=0.03, mission="Hayabusa2# (2031)"),
    "2008 ev5":    dict(label="341843 (2008 EV5, est.)", kind="NEO (Aten, oblate)", tax="C-type", rgb=(88, 89, 92), axes=(1.0, 0.96, 0.78), bilobe=0.06, diam_km=0.40, mission="Arecibo radar (oblate ridge)"),
    "2000 sg344":  dict(label="2000 SG344 (est.)", kind="NEO (Aten, low-Δv)", tax="S-type", rgb=(148, 142, 134), axes=(1.0, 0.78, 0.62), bilobe=0.14, diam_km=0.037, mission="Candidate mission target"),
}


def canonical_minor_body(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    s = str(name).strip().lower()
    if s in _MINOR_ALIASES:
        return _MINOR_ALIASES[s]
    if s in _PROC_MINOR_PROFILES:
        return s
    for k, v in _MINOR_ALIASES.items():
        if len(k) >= 4 and k in s:
            return v
    for k in _PROC_MINOR_PROFILES:
        if k in s:
            return k
    return None


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # area-weighted
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    vn /= np.maximum(ln, 1e-9)
    return np.ascontiguousarray(vn, dtype=np.float32)


def _procedural_asteroid(seed_str: str, axes=(1.0, 0.76, 0.60), bilobe: float = 0.16):
    from ..proximity import icosphere_mesh
    v, f = icosphere_mesh(1.0, subdivisions=3)  # 642 verts, 1280 faces
    seed = abs(hash(seed_str.lower())) % (2**31 - 1)
    rng = np.random.default_rng(seed)
    # Multi-frequency sinusoidal relief + subtle impact craters
    dirs = v / np.linalg.norm(v, axis=1, keepdims=True)
    r = np.ones(len(v), dtype=np.float64)
    for freq, amp in [(2.2, 0.10), (4.1, 0.055), (7.5, 0.025)]:
        kvec = rng.normal(size=(3, 3))
        ph = rng.uniform(0, 2 * math.pi, 3)
        for j in range(3):
            r += amp * np.sin(freq * (dirs @ kvec[j]) + ph[j]) / 3.0
    # Slight contact-binary pinch around x = 0
    if bilobe > 0.0:
        r *= 1.0 - bilobe * np.exp(-(dirs[:, 0] / 0.28) ** 2)
    # Subtle craters
    for _ in range(12):
        cdir = rng.normal(size=3)
        cdir /= np.linalg.norm(cdir)
        ang = np.arccos(np.clip(dirs @ cdir, -1.0, 1.0))
        rad = rng.uniform(0.14, 0.36)
        u = ang / rad
        bowl = np.where(u < 1.0, -0.055 * (1.0 - u * u), 0.015 * np.exp(-((u - 1.05) / 0.18) ** 2))
        r += bowl
    v = dirs * r[:, None] * np.asarray(axes, float)[None, :]
    v -= v.mean(axis=0)
    v /= float(np.linalg.norm(v, axis=1).max())
    return np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.uint32)


_MINOR_MESH_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def load_minor_body_mesh(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, bool]:
    """Return ``(verts, norms, faces_u32, meta, is_real_shape)`` (cached)."""
    key = canonical_minor_body(name) or str(name).strip().lower()
    is_real = False
    if key in MINOR_BODY_CATALOG and (SHAPES_DIR / f"{key}.npz").is_file():
        is_real = True
        meta = dict(MINOR_BODY_CATALOG[key])
    elif key in _PROC_MINOR_PROFILES:
        meta = dict(_PROC_MINOR_PROFILES[key])
    else:
        meta = dict(label=f"{name} (procedural)", kind="Minor body", tax="S-type",
                    rgb=(148, 144, 138), axes=(1.0, 0.78, 0.62), bilobe=0.14,
                    diam_km=1.0, mission="Estimated rocky shape")

    if key not in _MINOR_MESH_CACHE:
        if is_real:
            with np.load(SHAPES_DIR / f"{key}.npz") as z:
                v = np.ascontiguousarray(z["verts"], dtype=np.float32)
                f = np.ascontiguousarray(z["faces"], dtype=np.uint32)
        else:
            v, f = _procedural_asteroid(key, meta.get("axes", (1.0, 0.78, 0.62)), meta.get("bilobe", 0.14))
        n = _compute_vertex_normals(v, f)
        _MINOR_MESH_CACHE[key] = (v, n, f)
    v, n, f = _MINOR_MESH_CACHE[key]
    return v, n, f, meta, is_real


_ROCK_VS = """
#version 120
varying vec3 v_pos_eye;
varying vec3 v_obj_pos;
varying vec3 v_obj_norm;
void main() {
    v_obj_pos = gl_Vertex.xyz;
    v_obj_norm = normalize(gl_Normal);
    vec4 pe = gl_ModelViewMatrix * gl_Vertex;
    v_pos_eye = pe.xyz;
    gl_Position = gl_ProjectionMatrix * pe;
}
"""

_ROCK_FS = """
#version 120
uniform sampler2D u_detail;
uniform int u_has_detail;
uniform vec3 u_base_color;
uniform vec3 u_sun_eye;
uniform float u_roughness;
uniform float u_crat_amp;
uniform float u_seed;
varying vec3 v_pos_eye;
varying vec3 v_obj_pos;
varying vec3 v_obj_norm;

// Fast 3D hash-based value noise (avoid GLSL 1.20 built-in 'noise3')
float vhash(vec3 p) {
    p = fract(p * 0.3183099 + vec3(0.11, 0.17, 0.23));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float vnoise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(vhash(i + vec3(0.0, 0.0, 0.0)), vhash(i + vec3(1.0, 0.0, 0.0)), f.x),
            mix(vhash(i + vec3(0.0, 1.0, 0.0)), vhash(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
        mix(mix(vhash(i + vec3(0.0, 0.0, 1.0)), vhash(i + vec3(1.0, 0.0, 1.0)), f.x),
            mix(vhash(i + vec3(0.0, 1.0, 1.0)), vhash(i + vec3(1.0, 1.0, 1.0)), f.x), f.y), f.z);
}
float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
        v += a * vnoise(p);
        p *= 2.07;
        a *= 0.5;
    }
    return v;
}

// Mirrored UV remap restricted to mid-latitudes of moon.jpg (eliminates polar stretch & seams)
vec2 mirror_uv(vec2 uv) {
    vec2 f = fract(uv);
    vec2 m = 1.0 - abs(f * 2.0 - 1.0);
    return vec2(0.04 + m.x * 0.92, 0.16 + m.y * 0.68);
}

// Seamless triplanar sample of real cratered lunar/regolith photo texture
float tri_detail(vec3 p, vec3 w, float sc, vec2 off) {
    float hx = texture2D(u_detail, mirror_uv(p.yz * sc + off + vec2(0.17, 0.31))).r;
    float hy = texture2D(u_detail, mirror_uv(p.zx * sc + off + vec2(0.53, 0.19))).r;
    float hz = texture2D(u_detail, mirror_uv(p.xy * sc + off + vec2(0.29, 0.71))).r;
    return hx * w.x + hy * w.y + hz * w.z;
}

float rock_height(vec3 p, vec3 w, vec2 off, vec2 off2) {
    if (u_has_detail > 0) {
        float h1 = tri_detail(p, w, 0.44, off);
        float h2 = tri_detail(p + vec3(0.37, -0.21, 0.59), w, 1.38, off2);
        return h1 * 0.60 + h2 * 0.40;
    }
    return fbm3(p * 7.5 + vec3(u_seed)) * 0.65 + fbm3(p * 22.0) * 0.35;
}

void main() {
    vec3 No = normalize(v_obj_norm);
    if (!gl_FrontFacing) No = -No;
    vec3 w = abs(No);
    w = pow(w, vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-4);

    vec2 off = vec2(fract(u_seed * 0.371), fract(u_seed * 0.719));
    vec2 off2 = vec2(fract(u_seed * 0.613 + 0.25), fract(u_seed * 0.293 + 0.41));

    // Finite-difference object-space bump mapping for crisp crater rims & boulders
    float eps = 0.0055;
    float hc = rock_height(v_obj_pos, w, off, off2);
    vec3 dh = vec3(
        rock_height(v_obj_pos + vec3(eps, 0.0, 0.0), w, off, off2) - hc,
        rock_height(v_obj_pos + vec3(0.0, eps, 0.0), w, off, off2) - hc,
        rock_height(v_obj_pos + vec3(0.0, 0.0, eps), w, off, off2) - hc
    );
    dh -= No * dot(dh, No);
    float bump_k = 3.2 + 5.8 * u_crat_amp;
    vec3 N_obj = normalize(No - dh * bump_k);

    vec3 N = normalize(gl_NormalMatrix * N_obj);
    vec3 N_macro = normalize(gl_NormalMatrix * No);
    vec3 V = normalize(-v_pos_eye);
    vec3 L = normalize(u_sun_eye);

    float mu0_macro = dot(N_macro, L);
    float mu0 = max(dot(N, L), 0.0);
    // Soft self-shadowing cutoff so bumps never glow on the dark terminator side
    float term_mask = smoothstep(-0.14, 0.18, mu0_macro);
    mu0 *= term_mask;
    float mu = max(dot(N, V), 0.001);

    // Hapke-inspired Lambert + Lommel-Seeliger blend (deep crisp terminator + dusty midtones)
    float ls = mu0 / max(mu0 + mu, 0.14);
    float diff = mix(mu0, ls * 1.12, 0.28);

    // Multi-scale regolith mottling + crater-floor darkening + subtle warm/cool mineral variation
    float macro = fbm3(v_obj_pos * 3.6 + vec3(u_seed * 1.7));
    float fine = fbm3(v_obj_pos * 26.0 + vec3(u_seed * 0.9));
    float detail_mod = 1.0 + (hc - 0.50) * (1.25 + 1.45 * u_crat_amp) + (fine - 0.50) * 0.24;
    float cavity = mix(0.76, 1.18, smoothstep(0.26, 0.74, macro));
    float ao = 0.68 + 0.32 * clamp(length(v_obj_pos), 0.35, 1.0);
    vec3 tint = mix(vec3(0.94, 0.95, 1.02), vec3(1.06, 1.00, 0.92), macro);
    vec3 albedo = u_base_color * tint * detail_mod * cavity * ao;

    // Slight metallic glint for M-type bodies (Psyche, Kleopatra)
    vec3 spec = vec3(0.0);
    float met = max(0.0, 1.0 - u_roughness);
    if (met > 0.14 && mu0 > 0.0) {
        vec3 H = normalize(L + V);
        spec = vec3(0.90, 0.93, 0.98) * pow(max(dot(N, H), 0.0), 22.0) * met * 0.42 * term_mask;
    }

    // Stark airless-space ambient + subtle cool back-rim so dark silhouettes stay legible
    float rim = pow(1.0 - clamp(dot(N_macro, V), 0.0, 1.0), 3.6) * 0.065;
    float ambient = 0.055;
    vec3 col = albedo * (ambient + (1.12 - ambient) * diff) + spec + vec3(0.55, 0.66, 0.84) * rim;
    // Gentle highlight compression only above mid-grey (preserves true dark charcoal albedos)
    col = col / (vec3(1.0) + col * 0.28);
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

_TAIL_VS = """
#version 120
varying vec3 v_norm_eye;
varying vec3 v_pos_eye;
varying vec4 v_col;
void main() {
    v_col = gl_Color;
    v_norm_eye = normalize(gl_NormalMatrix * gl_Normal);
    vec4 pe = gl_ModelViewMatrix * gl_Vertex;
    v_pos_eye = pe.xyz;
    gl_Position = gl_ProjectionMatrix * pe;
}
"""

_TAIL_FS = """
#version 120
varying vec3 v_norm_eye;
varying vec3 v_pos_eye;
varying vec4 v_col;
void main() {
    float ndotv = abs(dot(normalize(v_norm_eye), normalize(-v_pos_eye)));
    float soft = pow(clamp(ndotv, 0.0, 1.0), 2.4);
    gl_FragColor = vec4(v_col.rgb, v_col.a * soft);
}
"""


class GLMinorBodyItem(GLGraphicsItem):
    """Realistic 3D minor body using bundled NASA/ESA/JAXA meshes + regolith shader."""

    def __init__(self, name: str, radius: float = 1.0,
                 sun_dir: tuple[float, float, float] = (0.76, 0.48, 0.32),
                 spin_deg: float = 0.0, show_coma: Optional[bool] = None, parent=None):
        super().__init__(parent)
        self.body_name = name
        self.body_key = canonical_minor_body(name) or name.lower()
        self.radius = float(radius)
        self.spin_deg = float(spin_deg)
        sd = np.asarray(sun_dir, dtype=np.float32)
        n = float(np.linalg.norm(sd))
        self.sun_dir = sd / n if n > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self._verts, self._norms, self._faces, self.meta, self.is_real = load_minor_body_mesh(name)
        rgb = self.meta.get("rgb", (150, 146, 140))
        self.base_color = tuple(c / 255.0 for c in rgb)
        self.roughness = float(self.meta.get("rough", 0.88))
        self.crat_amp = float(self.meta.get("crat", 0.22))
        self.is_comet = bool(self.meta.get("comet", False)) if show_coma is None else bool(show_coma)
        # Deterministic per-body offset for unique crater/regolith sampling
        self._seed = float(sum((i + 1) * ord(ch) for i, ch in enumerate(self.body_key)) % 97) + 0.37
        self.setGLOptions("opaque")

    def set_sun_dir(self, sun_dir):
        sd = np.asarray(sun_dir, dtype=np.float32)
        n = float(np.linalg.norm(sd))
        if n > 1e-9:
            self.sun_dir = sd / n

    def paint(self):
        prog = _get_program("rock_v3", _ROCK_VS, _ROCK_FS)
        detail_tid = _get_gl_texture("moon", clamp_v=False, clamp_u=False) if prog is not None else 0
        GL.glPushAttrib(GL.GL_ENABLE_BIT | GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT
                        | GL.GL_POLYGON_BIT | GL.GL_TEXTURE_BIT | GL.GL_LIGHTING_BIT)
        pushed = _push_item_matrices(self)
        try:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)
            GL.glDisable(GL.GL_CULL_FACE)  # some radar meshes have occasional flipped seams

            mv = np.asarray(GL.glGetFloatv(GL.GL_MODELVIEW_MATRIX), dtype=np.float32).reshape(4, 4)
            se = mv[:3, :3].T @ self.sun_dir
            se /= max(float(np.linalg.norm(se)), 1e-9)

            GL.glPushMatrix()
            try:
                if self.spin_deg != 0.0:
                    GL.glRotatef(self.spin_deg, 0.0, 0.0, 1.0)
                GL.glScalef(self.radius, self.radius, self.radius)

                if prog is not None:
                    dummy_tid = _get_dummy_texture()
                    GL.glUseProgram(prog)
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, detail_tid or dummy_tid)
                    GL.glUniform1i(GL.glGetUniformLocation(prog, "u_detail"), 0)
                    GL.glUniform1i(GL.glGetUniformLocation(prog, "u_has_detail"), 1 if detail_tid else 0)
                    GL.glUniform3f(GL.glGetUniformLocation(prog, "u_base_color"), *self.base_color)
                    GL.glUniform3f(GL.glGetUniformLocation(prog, "u_sun_eye"), float(se[0]), float(se[1]), float(se[2]))
                    GL.glUniform1f(GL.glGetUniformLocation(prog, "u_roughness"), self.roughness)
                    GL.glUniform1f(GL.glGetUniformLocation(prog, "u_crat_amp"), self.crat_amp)
                    GL.glUniform1f(GL.glGetUniformLocation(prog, "u_seed"), self._seed)
                else:
                    GL.glColor4f(*self.base_color, 1.0)
                    GL.glEnable(GL.GL_NORMALIZE)
                    GL.glEnable(GL.GL_LIGHTING)
                    GL.glEnable(GL.GL_LIGHT0)
                    GL.glEnable(GL.GL_COLOR_MATERIAL)
                    GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (*self.sun_dir, 0.0))

                GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
                GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
                GL.glVertexPointer(3, GL.GL_FLOAT, 0, self._verts)
                GL.glNormalPointer(GL.GL_FLOAT, 0, self._norms)
                GL.glDrawElements(GL.GL_TRIANGLES, self._faces.size, GL.GL_UNSIGNED_INT, self._faces)
                GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
                GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

                if prog is not None:
                    GL.glUseProgram(0)
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            finally:
                GL.glPopMatrix()

            # Glowing coma + anti-solar ion/dust tail for comets (e.g. 67P)
            if self.is_comet:
                self._paint_comet_tail(se)
        finally:
            _pop_item_matrices(pushed)
            GL.glPopAttrib()

    def _paint_comet_tail(self, sun_eye=None):
        anti = -np.asarray(self.sun_dir, dtype=np.float32)
        anti /= max(float(np.linalg.norm(anti)), 1e-9)
        up = np.array([0.0, 0.0, 1.0], np.float32) if abs(anti[2]) < 0.9 else np.array([1.0, 0.0, 0.0], np.float32)
        u = np.cross(anti, up); u /= np.linalg.norm(u)
        v = np.cross(anti, u); v /= np.linalg.norm(v)
        r = self.radius
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_TEXTURE_2D)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
        GL.glDepthMask(GL.GL_FALSE)

        # Soft glowing spherical coma halo
        hprog = _get_program("halo", _HALO_VS, _HALO_FS)
        if hprog is not None:
            sv, sn, su, si = _unit_uv_sphere(24, 36)
            GL.glEnable(GL.GL_CULL_FACE)
            GL.glCullFace(GL.GL_FRONT)
            for hsc, alpha, col in [(1.70, 0.19, (0.62, 0.86, 1.0)), (2.40, 0.08, (0.78, 0.90, 1.0))]:
                GL.glPushMatrix()
                GL.glScalef(r * hsc, r * hsc, r * hsc)
                GL.glUseProgram(hprog)
                GL.glUniform3f(GL.glGetUniformLocation(hprog, "u_color"), *col)
                sx, sy, sz = (float(sun_eye[0]), float(sun_eye[1]), float(sun_eye[2])) if sun_eye is not None else (0.0, 0.0, 1.0)
                GL.glUniform3f(GL.glGetUniformLocation(hprog, "u_sun_eye"), sx, sy, sz)
                GL.glUniform1f(GL.glGetUniformLocation(hprog, "u_alpha"), alpha)
                GL.glUniform1f(GL.glGetUniformLocation(hprog, "u_power"), 2.1)
                peak = math.sqrt(max(1e-3, 1.0 - 1.0 / (hsc * hsc)))
                GL.glUniform1f(GL.glGetUniformLocation(hprog, "u_peak"), peak)
                GL.glUniform1f(GL.glGetUniformLocation(hprog, "u_emissive"), 1.0)
                _draw_indexed_sphere(sv, -sn, su, si)
                GL.glUseProgram(0)
                GL.glPopMatrix()

        # Soft-edged volumetric twin anti-solar tail cones (cyan ion tail + curved warm dust tail)
        GL.glDisable(GL.GL_CULL_FACE)
        tprog = _get_program("comet_tail", _TAIL_VS, _TAIL_FS)
        if tprog is not None:
            GL.glUseProgram(tprog)
        n_seg = 40
        n_rings = 7
        th = np.linspace(0.0, 2.0 * math.pi, n_seg + 1, dtype=np.float32)
        ts = np.linspace(0.0, 1.0, n_rings + 1, dtype=np.float32)
        layers = [
            (r * 6.0, r * 0.34, r * 1.05, (0.36, 0.78, 1.00), 0.24, 0.0, 0.0),    # bright inner ion core
            (r * 6.6, r * 0.62, r * 1.75, (0.42, 0.76, 1.00), 0.14, 0.0, 0.0),    # outer ion sheath
            (r * 4.8, r * 0.66, r * 2.35, (1.00, 0.90, 0.68), 0.16, 0.85, 0.32),  # curved warm dust tail
        ]
        for length, rad0, rad1, col, a0, curve_u, curve_v in layers:
            for k in range(n_rings):
                t0, t1 = float(ts[k]), float(ts[k + 1])
                f0 = (1.0 - t0) ** 1.55
                f1 = (1.0 - t1) ** 1.55
                r_a = rad0 + (rad1 - rad0) * t0
                r_b = rad0 + (rad1 - rad0) * t1
                c_a = anti * (r * 0.08 + length * t0) + (curve_u * u + curve_v * v) * (r * t0 * t0 * 1.6)
                c_b = anti * (r * 0.08 + length * t1) + (curve_u * u + curve_v * v) * (r * t1 * t1 * 1.6)
                GL.glBegin(GL.GL_TRIANGLE_STRIP)
                for a in th:
                    dir_r = math.cos(float(a)) * u + math.sin(float(a)) * v
                    GL.glNormal3f(float(dir_r[0]), float(dir_r[1]), float(dir_r[2]))
                    p0 = c_a + dir_r * r_a
                    p1 = c_b + dir_r * r_b
                    GL.glColor4f(col[0], col[1], col[2], a0 * f0)
                    GL.glVertex3f(float(p0[0]), float(p0[1]), float(p0[2]))
                    GL.glColor4f(col[0], col[1], col[2], a0 * f1)
                    GL.glVertex3f(float(p1[0]), float(p1[1]), float(p1[2]))
                GL.glEnd()
        if tprog is not None:
            GL.glUseProgram(0)


class GLSpacecraftItem(gl.GLGraphicsItem.GLGraphicsItem):
    """Attitude-driven 3D spacecraft mesh (gold MLI bus + dual blue solar wings + HGA dish).

    Body frame convention:
      * ``+X`` forward / velocity
      * ``±Y`` deployed solar array wings
      * ``+Z`` payload / nadir boresight (HGA dish on ``-Z``)
    """

    def __init__(self, scale: float = 0.08, color=(235, 188, 72), wing_color=(42, 118, 220),
                 show_axes: bool = True, parentItem=None):
        super().__init__(parentItem=parentItem)
        self.scale_unit = float(scale)
        self.bus_col = tuple(c / 255.0 if c > 1.0 else float(c) for c in color[:3])
        self.wing_col = tuple(c / 255.0 if c > 1.0 else float(c) for c in wing_color[:3])
        self.show_axes = bool(show_axes)
        self._pos = np.zeros(3, dtype=np.float64)
        self._dcm = np.eye(3, dtype=np.float64)

    def set_pose(self, pos, dcm=None):
        self._pos = np.asarray(pos, dtype=np.float64).reshape(3)
        if dcm is not None:
            self._dcm = np.asarray(dcm, dtype=np.float64).reshape(3, 3)
        self.update()

    @staticmethod
    def _draw_box(hx: float, hy: float, hz: float):
        faces = [
            ((1, 0, 0),  [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
            ((-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)]),
            ((0, 1, 0),  [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)]),
            ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
            ((0, 0, 1),  [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
            ((0, 0, -1), [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)]),
        ]
        GL.glBegin(GL.GL_QUADS)
        for n, pts in faces:
            GL.glNormal3f(*n)
            for p in pts:
                GL.glVertex3f(*p)
        GL.glEnd()

    def paint(self):
        s = self.scale_unit
        if s <= 0.0:
            return
        GL.glPushAttrib(GL.GL_ENABLE_BIT | GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT | GL.GL_LIGHTING_BIT)
        pushed = _push_item_matrices(self)
        try:
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glDisable(GL.GL_BLEND)
            GL.glEnable(GL.GL_LIGHTING)
            GL.glEnable(GL.GL_LIGHT0)
            GL.glEnable(GL.GL_COLOR_MATERIAL)
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (0.76, 0.48, 0.32, 0.0))
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (1.0, 1.0, 1.0, 1.0))
            GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, (0.35, 0.38, 0.44, 1.0))

            # Build column-major OpenGL 4x4 transform from (_pos, _dcm)
            M = np.eye(4, dtype=np.float32)
            M[:3, :3] = self._dcm.astype(np.float32)
            M[:3, 3] = self._pos.astype(np.float32)
            GL.glPushMatrix()
            GL.glMultMatrixf(M.T.ravel())

            # 1. Spacecraft bus (gold MLI thermal blanket)
            GL.glColor4f(*self.bus_col, 1.0)
            self._draw_box(0.45 * s, 0.40 * s, 0.55 * s)

            # 2. Solar array wings (±Y) + silver yoke struts
            GL.glColor4f(0.80, 0.84, 0.90, 1.0)
            GL.glPushMatrix(); GL.glTranslatef(0.0, 0.60 * s, 0.0); self._draw_box(0.06 * s, 0.22 * s, 0.06 * s); GL.glPopMatrix()
            GL.glPushMatrix(); GL.glTranslatef(0.0, -0.60 * s, 0.0); self._draw_box(0.06 * s, 0.22 * s, 0.06 * s); GL.glPopMatrix()

            GL.glColor4f(*self.wing_col, 1.0)
            GL.glPushMatrix(); GL.glTranslatef(0.0, 1.85 * s, 0.0); self._draw_box(0.42 * s, 1.10 * s, 0.035 * s); GL.glPopMatrix()
            GL.glPushMatrix(); GL.glTranslatef(0.0, -1.85 * s, 0.0); self._draw_box(0.42 * s, 1.10 * s, 0.035 * s); GL.glPopMatrix()

            # 3. Parabolic High-Gain Antenna dish on -Z face (bright white)
            GL.glColor4f(0.92, 0.94, 0.98, 1.0)
            n_d = 18
            r_d = 0.48 * s
            z_base = -0.62 * s
            GL.glBegin(GL.GL_TRIANGLE_FAN)
            GL.glNormal3f(0.0, 0.0, -1.0)
            GL.glVertex3f(0.0, 0.0, z_base - 0.12 * s)
            for k in range(n_d + 1):
                a = 2.0 * math.pi * k / n_d
                GL.glVertex3f(r_d * math.cos(a), r_d * math.sin(a), z_base - 0.28 * s)
            GL.glEnd()

            # 4. Crisp body-axis triad (+X red, +Y green, +Z cyan boresight)
            if self.show_axes:
                GL.glDisable(GL.GL_LIGHTING)
                GL.glLineWidth(2.0)
                GL.glBegin(GL.GL_LINES)
                GL.glColor4f(1.0, 0.42, 0.42, 0.95); GL.glVertex3f(0, 0, 0); GL.glVertex3f(1.25 * s, 0, 0)
                GL.glColor4f(0.45, 0.95, 0.55, 0.95); GL.glVertex3f(0, 0, 0); GL.glVertex3f(0, 1.25 * s, 0)
                GL.glColor4f(0.35, 0.88, 1.0, 0.95); GL.glVertex3f(0, 0, 0); GL.glVertex3f(0, 0, 1.45 * s)
                GL.glEnd()

            GL.glPopMatrix()
        finally:
            _pop_item_matrices(pushed)
            GL.glPopAttrib()


class GLSensorConeItem(gl.GLGraphicsItem.GLGraphicsItem):
    """Translucent 3D sensor Field-of-View cone projected onto a central spherical body."""

    def __init__(self, half_angle_deg: float = 22.0, body_radius: float = 1.0,
                 color=(72, 224, 255), alpha: float = 0.22, n_seg: int = 40, parentItem=None):
        super().__init__(parentItem=parentItem)
        self.half_angle_rad = math.radians(max(1.0, min(85.0, float(half_angle_deg))))
        self.body_radius = float(body_radius)
        self.color = tuple(c / 255.0 if c > 1.0 else float(c) for c in color[:3])
        self.alpha = float(alpha)
        self.n_seg = max(12, int(n_seg))
        self._apex = np.array([1.2 * body_radius, 0.0, 0.0], dtype=np.float64)
        self._boresight = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        self._ring = np.zeros((self.n_seg + 1, 3), dtype=np.float32)
        self._recompute_ring()

    def set_geometry(self, apex, boresight, half_angle_deg: float | None = None):
        self._apex = np.asarray(apex, dtype=np.float64).reshape(3)
        b = np.asarray(boresight, dtype=np.float64).reshape(3)
        bn = float(np.linalg.norm(b))
        self._boresight = b / bn if bn > 1e-12 else np.array([0.0, 0.0, -1.0])
        if half_angle_deg is not None:
            self.half_angle_rad = math.radians(max(1.0, min(85.0, float(half_angle_deg))))
        self._recompute_ring()
        self.update()

    def _recompute_ring(self):
        p = self._apex
        b = self._boresight
        up = np.array([0.0, 0.0, 1.0]) if abs(b[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(b, up); u /= max(float(np.linalg.norm(u)), 1e-12)
        v = np.cross(b, u); v /= max(float(np.linalg.norm(v)), 1e-12)
        ca, sa = math.cos(self.half_angle_rad), math.sin(self.half_angle_rad)
        R = self.body_radius * 1.004
        p2 = float(np.dot(p, p))
        fallback_len = max(0.35 * self.body_radius, math.sqrt(max(p2, R * R)) - R)
        ring = np.empty((self.n_seg + 1, 3), dtype=np.float32)
        for k in range(self.n_seg + 1):
            ang = 2.0 * math.pi * k / self.n_seg
            d = ca * b + sa * (math.cos(ang) * u + math.sin(ang) * v)
            # Ray-sphere intersection |p + t d|^2 = R^2
            pd = float(np.dot(p, d))
            disc = pd * pd - (p2 - R * R)
            if disc >= 0.0:
                t_hit = -pd - math.sqrt(disc)
                if t_hit <= 0.0:
                    t_hit = fallback_len
            else:
                # Horizon tangent distance
                t_hit = math.sqrt(max(p2 - R * R, 0.0)) if p2 > R * R else fallback_len
            ring[k] = (p + t_hit * d).astype(np.float32)
        self._ring = ring

    def paint(self):
        GL.glPushAttrib(GL.GL_ENABLE_BIT | GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT | GL.GL_LIGHTING_BIT)
        pushed = _push_item_matrices(self)
        try:
            GL.glDisable(GL.GL_LIGHTING)
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)

            ax, ay, az = float(self._apex[0]), float(self._apex[1]), float(self._apex[2])
            r, g, b = self.color
            # Translucent cone mantle
            GL.glBegin(GL.GL_TRIANGLE_FAN)
            GL.glColor4f(r, g, b, self.alpha * 1.15)
            GL.glVertex3f(ax, ay, az)
            GL.glColor4f(r, g, b, self.alpha * 0.65)
            for pt in self._ring:
                GL.glVertex3f(float(pt[0]), float(pt[1]), float(pt[2]))
            GL.glEnd()

            # Bright swath perimeter ring on the body surface
            GL.glLineWidth(2.2)
            GL.glColor4f(min(1.0, r + 0.15), min(1.0, g + 0.15), min(1.0, b + 0.15), 0.92)
            GL.glBegin(GL.GL_LINE_STRIP)
            for pt in self._ring:
                GL.glVertex3f(float(pt[0]), float(pt[1]), float(pt[2]))
            GL.glEnd()

            GL.glDepthMask(GL.GL_TRUE)
        finally:
            _pop_item_matrices(pushed)
            GL.glPopAttrib()


class GLShadowConeItem(gl.GLGraphicsItem.GLGraphicsItem):
    """Translucent 3D planetary umbra/penumbra shadow cylinder + golden Sun direction arrow."""

    def __init__(self, body_radius: float = 1.0, length: float = 4.0,
                 sun_dir=(0.76, 0.48, 0.32), n_seg: int = 44, parentItem=None):
        super().__init__(parentItem=parentItem)
        self.body_radius = float(body_radius)
        self.length = float(length)
        s = np.asarray(sun_dir, dtype=np.float64).reshape(3)
        sn = float(np.linalg.norm(s))
        self.sun_dir = s / sn if sn > 1e-12 else np.array([1.0, 0.0, 0.0])
        self.n_seg = max(16, int(n_seg))

    def set_sun_dir(self, sun_dir):
        s = np.asarray(sun_dir, dtype=np.float64).reshape(3)
        sn = float(np.linalg.norm(s))
        if sn > 1e-12:
            self.sun_dir = s / sn
            self.update()

    def paint(self):
        s = self.sun_dir
        anti = -s
        up = np.array([0.0, 0.0, 1.0]) if abs(anti[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(anti, up); u /= max(float(np.linalg.norm(u)), 1e-12)
        v = np.cross(anti, u); v /= max(float(np.linalg.norm(v)), 1e-12)
        R = self.body_radius * 0.995
        L = self.length
        th = np.linspace(0.0, 2.0 * math.pi, self.n_seg + 1)

        GL.glPushAttrib(GL.GL_ENABLE_BIT | GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT | GL.GL_LIGHTING_BIT)
        pushed = _push_item_matrices(self)
        try:
            GL.glDisable(GL.GL_LIGHTING)
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)

            # Inner umbra shadow cylinder (slightly tapering) + outer penumbra sheath
            for r_end_fac, col, a0, a1 in [
                (0.92, (0.04, 0.07, 0.16), 0.34, 0.04),
                (1.16, (0.14, 0.22, 0.42), 0.12, 0.01),
            ]:
                GL.glBegin(GL.GL_TRIANGLE_STRIP)
                for ang in th:
                    radial = math.cos(float(ang)) * u + math.sin(float(ang)) * v
                    p0 = radial * R + anti * (0.02 * R)
                    p1 = radial * (R * r_end_fac) + anti * L
                    GL.glColor4f(col[0], col[1], col[2], a0)
                    GL.glVertex3f(float(p0[0]), float(p0[1]), float(p0[2]))
                    GL.glColor4f(col[0], col[1], col[2], a1)
                    GL.glVertex3f(float(p1[0]), float(p1[1]), float(p1[2]))
                GL.glEnd()

            # Crisp golden Sun-direction vector arrow on the sunlit side
            p_s0 = s * (R * 1.18)
            p_s1 = s * (R * 1.18 + min(L * 0.42, R * 1.45))
            GL.glLineWidth(2.6)
            GL.glBegin(GL.GL_LINES)
            GL.glColor4f(1.0, 0.84, 0.32, 0.92)
            GL.glVertex3f(float(p_s0[0]), float(p_s0[1]), float(p_s0[2]))
            GL.glVertex3f(float(p_s1[0]), float(p_s1[1]), float(p_s1[2]))
            # Arrowhead fins
            tip_back = p_s1 - s * (0.16 * R)
            for fin in (u, -u, v, -v):
                pf = tip_back + fin * (0.08 * R)
                GL.glVertex3f(float(p_s1[0]), float(p_s1[1]), float(p_s1[2]))
                GL.glVertex3f(float(pf[0]), float(pf[1]), float(pf[2]))
            GL.glEnd()

            GL.glDepthMask(GL.GL_TRUE)
        finally:
            _pop_item_matrices(pushed)
            GL.glPopAttrib()



