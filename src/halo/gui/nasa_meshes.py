"""Fast OpenGL 2.1 multi-material textured vertex-array renderer for bundled 3D CAD meshes (.npz).

Supports both:
- v2 multi-part meshes with embedded JPEG/PNG UV flight textures (``GL_TEXTURE_2D`` +
  ``GL_TEXTURE_COORD_ARRAY``) and per-material metallic/roughness specular hints.
- v1 single-part vertex-colored meshes (e.g. ``saturn_v``, ``shuttle``, ``launch_pad``).

All meshes in ``halo/data/models/`` are derived from public-domain
NASA 3D Resources (https://github.com/nasa/NASA-3D-Resources) decoded from
glTF 2.0 (.glb) into compact compressed NumPy archives for zero-dependency 60 fps rendering.
A model that the user downloaded from ESA's SciFleet (``halo.esa_models``) is taken first.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from OpenGL import GL

from .. import esa_models

MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "models"


@dataclass
class _MeshPart:
    verts: np.ndarray            # (N, 3) float32
    norms: np.ndarray            # (N, 3) float32
    colors: np.ndarray           # (N, 3) uint8 sRGB
    faces: np.ndarray            # (M,) uint32 flattened
    uvs: Optional[np.ndarray]    # (N, 2) float32 or None
    tex_bytes: Optional[bytes]   # encoded JPEG/PNG bytes or None
    metallic: float = 0.45
    roughness: float = 0.45
    double_sided: bool = True


@dataclass
class _LoadedMesh:
    parts: list[_MeshPart]
    lo: np.ndarray
    hi: np.ndarray


_MESH_CACHE: dict[str, Optional[_LoadedMesh]] = {}
_TEX_CACHE: dict[tuple[int, str, int], int] = {}


def esa_mesh(key: str) -> Optional[Path]:
    """The model that the user downloaded from ESA (see `halo.esa_models`), or None."""
    p = esa_models.path(str(key).lower())
    return p if str(key).lower() in esa_models.MODELS and p.is_file() else None


def mesh_path(key: str) -> Path:
    return esa_mesh(key) or MODELS_DIR / f"{str(key).lower()}.npz"


def has_nasa_mesh(key: str) -> bool:
    return mesh_path(key).is_file()


def clear_mesh_cache() -> None:
    _MESH_CACHE.clear()
    _TEX_CACHE.clear()


def _linear_to_srgb_u8(c_u8: np.ndarray, *, textured: bool = False) -> np.ndarray:
    c_raw = c_u8.astype(np.float32) / 255.0
    if textured:
        c_srgb = np.clip(np.power(np.clip(c_raw, 0.0, 1.0), 1.0 / 2.2), 0.0, 1.0)
    else:
        c_srgb = np.clip(np.power(np.clip(c_raw, 0.0, 1.0), 1.0 / 2.2) * 0.96, 0.0, 1.0)
    return np.ascontiguousarray((c_srgb * 255.0).astype(np.uint8))


def load_nasa_mesh(key: str) -> Optional[_LoadedMesh]:
    """Return cached ``_LoadedMesh`` or ``None``."""
    k = str(key).lower()
    if k in _MESH_CACHE:
        return _MESH_CACHE[k]
    path = mesh_path(k)
    if not path.is_file():
        _MESH_CACHE[k] = None
        return None
    try:
        d = np.load(path)
        parts: list[_MeshPart] = []
        if "n_parts" in d:
            n_parts = int(d["n_parts"].reshape(-1)[0])
            lo = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
            hi = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
            for i in range(n_parts):
                V = np.ascontiguousarray(d[f"p{i}_v"], dtype=np.float32)
                N = np.ascontiguousarray(d[f"p{i}_n"], dtype=np.float32)
                F = np.ascontiguousarray(d[f"p{i}_f"].reshape(-1), dtype=np.uint32)
                has_tex = f"p{i}_tex" in d and f"p{i}_uv" in d
                C = _linear_to_srgb_u8(d[f"p{i}_c"], textured=has_tex)
                UV = np.ascontiguousarray(d[f"p{i}_uv"], dtype=np.float32) if has_tex else None
                tbytes = d[f"p{i}_tex"].tobytes() if has_tex else None
                mat = d[f"p{i}_mat"] if f"p{i}_mat" in d else np.array([0.45, 0.45, 1.0, 0.0], np.float32)
                parts.append(
                    _MeshPart(
                        verts=V, norms=N, colors=C, faces=F, uvs=UV, tex_bytes=tbytes,
                        metallic=float(mat[0]), roughness=float(mat[1]), double_sided=bool(mat[2] > 0.5),
                    )
                )
                if len(V):
                    lo = np.minimum(lo, V.min(axis=0).astype(np.float64))
                    hi = np.maximum(hi, V.max(axis=0).astype(np.float64))
            res = _LoadedMesh(parts=parts, lo=lo, hi=hi)
        else:
            # Legacy v1 single-part vertex-colored .npz
            V = np.ascontiguousarray(d["vertices"], dtype=np.float32)
            N = np.ascontiguousarray(d["normals"], dtype=np.float32)
            C = _linear_to_srgb_u8(d["colors"], textured=False)
            F = np.ascontiguousarray(d["faces"].reshape(-1), dtype=np.uint32)
            lo = V.min(axis=0).astype(np.float64)
            hi = V.max(axis=0).astype(np.float64)
            res = _LoadedMesh(parts=[_MeshPart(verts=V, norms=N, colors=C, faces=F, uvs=None, tex_bytes=None)], lo=lo, hi=hi)
    except Exception:
        res = None
    _MESH_CACHE[k] = res
    return res


def _get_part_texture(key: str, part_idx: int, tex_bytes: bytes) -> int:
    try:
        from PIL import Image
        from PySide6 import QtGui
        ctx = QtGui.QOpenGLContext.currentContext()
        ck = id(ctx) if ctx is not None else 0
    except Exception:
        return 0
    cache_key = (ck, key, part_idx)
    if cache_key in _TEX_CACHE:
        return _TEX_CACHE[cache_key]
    try:
        im = Image.open(io.BytesIO(tex_bytes)).convert("RGBA")
        W, H = im.size
        raw = im.tobytes()
        tid = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_GENERATE_MIPMAP, GL.GL_TRUE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, W, H, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, raw)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        _TEX_CACHE[cache_key] = tid
        return tid
    except Exception:
        _TEX_CACHE[cache_key] = 0
        return 0


def draw_nasa_mesh(
    key: str,
    *,
    scale: float = 1.0,
    align_bottom_z0: bool = False,
    rot_x: float = 0.0,
    rot_y: float = 0.0,
    rot_z: float = 0.0,
    offset=(0.0, 0.0, 0.0),
) -> bool:
    """Render a cached 3D triangle mesh using OpenGL client vertex arrays + UV textures.
    Returns True if rendered, False if the mesh is unavailable."""
    k = str(key).lower()
    m = load_nasa_mesh(k)
    if m is None:
        return False

    GL.glPushMatrix()
    if offset != (0.0, 0.0, 0.0):
        GL.glTranslatef(float(offset[0]), float(offset[1]), float(offset[2]))
    if rot_z:
        GL.glRotatef(float(rot_z), 0.0, 0.0, 1.0)
    if rot_y:
        GL.glRotatef(float(rot_y), 0.0, 1.0, 0.0)
    if rot_x:
        GL.glRotatef(float(rot_x), 1.0, 0.0, 0.0)
    GL.glScalef(float(scale), float(scale), float(scale))
    if align_bottom_z0:
        GL.glTranslatef(0.0, 0.0, -float(m.lo[2]))

    GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_TRUE)
    GL.glTexEnvi(GL.GL_TEXTURE_ENV, GL.GL_TEXTURE_ENV_MODE, GL.GL_MODULATE)
    GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
    GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
    GL.glEnableClientState(GL.GL_COLOR_ARRAY)
    try:
        for idx, part in enumerate(m.parts):
            spec = float(np.clip(0.28 + 0.55 * part.metallic * (1.0 - 0.5 * part.roughness), 0.18, 0.90))
            shin = float(np.clip(18.0 + 78.0 * (1.0 - part.roughness), 12.0, 96.0))
            GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, [spec, spec, spec, 1.0])
            GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, shin)

            tid = 0
            if part.tex_bytes is not None and part.uvs is not None:
                tid = _get_part_texture(k, idx, part.tex_bytes)

            if tid:
                GL.glEnable(GL.GL_TEXTURE_2D)
                GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
                GL.glEnableClientState(GL.GL_TEXTURE_COORD_ARRAY)
                GL.glTexCoordPointer(2, GL.GL_FLOAT, 0, part.uvs)
            else:
                GL.glDisable(GL.GL_TEXTURE_2D)
                GL.glDisableClientState(GL.GL_TEXTURE_COORD_ARRAY)

            GL.glVertexPointer(3, GL.GL_FLOAT, 0, part.verts)
            GL.glNormalPointer(GL.GL_FLOAT, 0, part.norms)
            GL.glColorPointer(3, GL.GL_UNSIGNED_BYTE, 0, part.colors)
            GL.glDrawElements(GL.GL_TRIANGLES, int(part.faces.size), GL.GL_UNSIGNED_INT, part.faces)

            if tid:
                GL.glDisableClientState(GL.GL_TEXTURE_COORD_ARRAY)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                GL.glDisable(GL.GL_TEXTURE_2D)
    finally:
        GL.glDisable(GL.GL_TEXTURE_2D)
        GL.glDisableClientState(GL.GL_TEXTURE_COORD_ARRAY)
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_FALSE)
        GL.glPopMatrix()
    return True
