"""3D models of ESA spacecraft, from ESA's SciFleet (https://scifleet.esa.int).

ESA offers the models for download but does not allow others to pass them on
(https://www.esa.int/Services/Terms_and_conditions), so Halo does not contain
them. `fetch` downloads the model of one spacecraft from ESA to this computer
and converts it to the format that the spacecraft page draws:

    halo models fetch juice
    halo models list

The files go to MODEL_DIR, in the user's own folder. If a model is there, Halo
shows it in place of its own drawing.
"""
from __future__ import annotations

import io
import os
import struct
import tempfile
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np

from .net import open_url

BASE = "https://scifleet.esa.int/downloads"
CREDIT = "3D model: ESA SciFleet"


def _model_dir() -> Path:
    env = os.environ.get("HALO_MODELS")
    if env:
        return Path(env)
    try:
        from platformdirs import user_data_dir
        return Path(user_data_dir("halo", appauthor=False)) / "models"
    except Exception:  # noqa: BLE001
        return Path.home() / ".cache" / "halo" / "models"


MODEL_DIR = _model_dir()

# key in Halo: (name at ESA, format, [(part of the object's name, picture with its colours)], size of the download in MB)
MODELS = {
    "bepicolombo": ("bepi_mcs", "obj", [("mpo", "MPO_BaseColor"), ("MTM", "MTM_BaseColor"), ("MMO", "4K/T_SM_MMO_02_BaseColor"),
                                        ("SunShield", "SunShield_BaseColor"), ("antena", "MPO_BaseColor"), ("Camera", "MTM_BaseColor")], 129),
    "euclid": ("euclid", "fbx", [], 17),
    "gaia": ("gaia", "obj", [("BottomFace", "BotFace_BaseColor"), ("", "low_Final_BaseColor")], 50),
    "juice": ("juice", "obj", [("", "BaseColor")], 23),
    "lisa_pathfinder": ("lisa_pathfinder", "obj", [("", "Albedo")], 10),
    "mars_express": ("mars_express", "obj", [("", "BaseColor")], 28),
    "rosetta": ("rosetta", "obj", [("", "Albedo")], 56),
    "smart_1": ("smart_1", "obj", [("", "Albedo")], 39),
    "soho": ("soho", "obj", [("", "Albedo")], 31),
    "solar_orbiter": ("solar_orbiter", "fbx", [], 31),
}

NO_ZIP = {"euclid"}                    # its pictures are inside the model file


def path(key: str) -> Path:
    """Where the converted model is, or will be."""
    return MODEL_DIR / f"{key}.npz"


def fetch(key: str, progress=None, dest=None) -> Path | None:
    """Download the model of one spacecraft from ESA and convert it.

    `progress(name, done, total)` is called with bytes; if it returns False the download stops and None is returned."""
    name, kind, rule, _ = MODELS[key]
    out = Path(dest) / f"{key}.npz" if dest else path(key)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for n in (f"{name}.{kind}", f"{name}_textures.zip")[:1 if key in NO_ZIP else 2]:
            f = Path(tmp) / n
            req = urllib.request.Request(f"{BASE}/{name}/{n}", headers={"User-Agent": "halo"})
            with open_url(req) as r, f.open("wb") as w:
                total, done = int(r.headers.get("Content-Length") or 0), 0
                while chunk := r.read(1 << 18):
                    w.write(chunk)
                    done += len(chunk)
                    if progress is not None and progress(n, done, total) is False:
                        return None
            if total and done != total:
                raise OSError(f"{n}: {done} of {total} bytes received")
            files.append(f)
        return convert(key, files[0], files[1] if len(files) > 1 else None, out)


# ---------------------------------------------------------------- Wavefront OBJ
def read_obj(file) -> list:
    """[(object, material, positions, texture coordinates, normals)], three rows for each triangle."""
    v, vt, vn, group, mat, faces = [], [], [], "", "", {}
    with open(file, encoding="latin-1") as fh:
        for line in fh:
            w = line.split()
            if not w:
                continue
            if w[0] == "v":
                v.append([float(x) for x in w[1:4]])
            elif w[0] == "vt":
                vt.append([float(x) for x in w[1:3]])
            elif w[0] == "vn":
                vn.append([float(x) for x in w[1:4]])
            elif w[0] in ("o", "g") and len(w) > 1:
                group = w[1]
            elif w[0] == "usemtl":
                mat = w[1] if len(w) > 1 else ""
            elif w[0] == "f":
                c = [[int(x) if x else 0 for x in (q.split("/") + ["", ""])[:3]] for q in w[1:]]
                L = faces.setdefault((group, mat), [])
                for k in range(1, len(c) - 1):
                    L += (c[0], c[k], c[k + 1])
    v, vt = np.array(v), np.array(vt or [[0.0, 0.0]])
    out = []
    for (g, m), L in faces.items():
        i = np.array(L)
        p = v[i[:, 0] - 1]
        n = np.array(vn)[i[:, 2] - 1] if vn and (i[:, 2] > 0).all() else _flat(p)
        out.append((g, m, p, vt[i[:, 1] - 1], n))
    return out


def _flat(p):
    n = np.cross(p[1::3] - p[::3], p[2::3] - p[::3])
    return np.repeat(n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None], 3, axis=0)


# ---------------------------------------------------------------- FBX, binary
def _fbx_nodes(b: bytes):
    """The tree of a binary FBX file: [(name, properties, children)]."""
    ver = struct.unpack_from("<I", b, 23)[0]
    fmt, size = ("<QQQB", 25) if ver >= 7500 else ("<IIIB", 13)

    def prop(o):
        t = chr(b[o])
        o += 1
        if t in "CBYILFD":
            f = {"C": "<b", "B": "<b", "Y": "<h", "I": "<i", "L": "<q", "F": "<f", "D": "<d"}[t]
            return struct.unpack_from(f, b, o)[0], o + struct.calcsize(f)
        if t in "SR":
            n = struct.unpack_from("<I", b, o)[0]
            return b[o + 4: o + 4 + n], o + 4 + n
        n, enc, length = struct.unpack_from("<III", b, o)
        raw = b[o + 12: o + 12 + length]
        return np.frombuffer(zlib.decompress(raw) if enc else raw, {"i": "<i4", "l": "<i8", "f": "<f4", "d": "<f8", "b": "i1", "c": "i1"}[t], n), \
            o + 12 + length

    def node(o):
        end, n, _, ln = struct.unpack_from(fmt, b, o)
        if end == 0:
            return None, o + size
        name = b[o + size: o + size + ln].decode("latin-1")
        o += size + ln
        props, kids = [], []
        for _ in range(n):
            x, o = prop(o)
            props.append(x)
        while o < end:
            k, o = node(o)
            if k is None:
                break
            kids.append(k)
        return (name, props, kids), end

    out, o = [], 27
    while o < len(b):
        k, o = node(o)
        if k is None:
            break
        out.append(k)
    return out


def _kid(n, name):
    return next((k for k in n[2] if k[0] == name), None)


def _p70(n):
    """The table of properties of an object: name -> values."""
    t = _kid(n, "Properties70") if n else None
    return {k[1][0].decode("latin-1"): k[1][4:] for k in t[2]} if t else {}


def _euler(deg):
    x, y, z = np.radians(np.asarray(deg, float))
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def _affine(R=None, t=None):
    A = np.eye(4)
    if R is not None:
        A[:3, :3] = R
    if t is not None:
        A[:3, 3] = np.asarray(t, float)
    return A


def _local(p):
    """Transformation of a node, pivots included, in the order that the FBX format prescribes."""
    g = lambda k, d=0.0: np.array(p.get(k, [d, d, d]), float)  # noqa: E731
    rp, sp = g("RotationPivot"), g("ScalingPivot")
    return (_affine(t=g("Lcl Translation")) @ _affine(t=g("RotationOffset")) @ _affine(t=rp) @ _affine(_euler(g("PreRotation")))
            @ _affine(_euler(g("Lcl Rotation"))) @ np.linalg.inv(_affine(_euler(g("PostRotation")))) @ _affine(t=-rp)
            @ _affine(t=g("ScalingOffset")) @ _affine(t=sp) @ _affine(np.diag(g("Lcl Scaling", 1.0))) @ _affine(t=-sp))


def _layer(n, data, index, corners, verts, poly):
    """Values of a layer (normals, texture coordinates) for every corner."""
    a = np.asarray(_kid(n, data)[1][0], float).reshape(-1, 2 if data == "UV" else 3)
    how = _kid(n, "MappingInformationType")[1][0]
    k = {b"ByPolygonVertex": corners, b"ByVertice": verts, b"ByVertex": verts, b"ByPolygon": poly}.get(how, np.zeros_like(corners))
    if _kid(n, "ReferenceInformationType")[1][0] == b"IndexToDirect" and _kid(n, index):
        k = np.asarray(_kid(n, index)[1][0])[k]
    return a[k]


def read_fbx(file) -> list:
    """[(object, (material, picture or "", its bytes if the file has them, colour), positions, texture coordinates, normals)],
    three rows for each triangle."""
    tree = {n[0]: n for n in _fbx_nodes(Path(file).read_bytes())}
    obj = {n[1][0]: n for n in tree["Objects"][2]}
    up, props = {}, {}
    for c in tree["Connections"][2]:
        up.setdefault(c[1][2], []).append(c[1][1])
        if c[1][0] == b"OP":
            props[(c[1][2], c[1][1])] = c[1][3]
    parent = {k: q for q, L in up.items() for k in L if q in obj and obj[q][0] == "Model" and k in obj and obj[k][0] == "Model"}

    def world(i):
        A = np.eye(4)
        while i in obj:
            A = _local(_p70(obj[i])) @ A
            i = parent.get(i)
        return A

    def picture(mat):
        """File name of the colour texture of a material, looked for through layered textures as well."""
        todo = [t for t in up.get(mat, []) if props.get((mat, t), b"") in (b"DiffuseColor", b"Maya|baseColor", b"Maya|TEX_color_map", b"")]
        while todo:
            t = todo.pop(0)
            if t in obj and obj[t][0] == "Texture":
                f = _kid(obj[t], "RelativeFilename") or _kid(obj[t], "FileName")
                inside = [_kid(obj[v], "Content") for v in up.get(t, []) if v in obj and obj[v][0] == "Video"]
                inside = [c[1][0] for c in inside if c and c[1] and len(c[1][0]) > 1000]
                return f[1][0].decode("latin-1").replace("\\", "/").split("/")[-1], inside[0] if inside else None
            todo += up.get(t, [])
        return "", None

    out = []
    for i, m in obj.items():
        if m[0] != "Model":
            continue
        geo = [g for g in up.get(i, []) if g in obj and obj[g][0] == "Geometry"]
        mats = [k for k in up.get(i, []) if k in obj and obj[k][0] == "Material"]
        p70 = _p70(m)
        A = world(i) @ _affine(t=p70.get("GeometricTranslation", [0, 0, 0])) @ _affine(_euler(p70.get("GeometricRotation", [0, 0, 0]))) \
            @ _affine(np.diag(np.array(p70.get("GeometricScaling", [1, 1, 1]), float)))
        for g in geo:
            g = obj[g]
            if _kid(g, "PolygonVertexIndex") is None:
                continue
            V = np.asarray(_kid(g, "Vertices")[1][0], float).reshape(-1, 3)
            idx = np.asarray(_kid(g, "PolygonVertexIndex")[1][0]).astype(np.int64)
            end = np.flatnonzero(idx < 0)
            start = np.r_[0, end[:-1] + 1]
            tri = np.concatenate([np.stack([np.full(e - s - 1, s), np.arange(s + 1, e), np.arange(s + 2, e + 1)], 1).ravel()
                                  for s, e in zip(start, end) if e - s >= 2])
            poly = np.searchsorted(end, tri)
            vi = np.where(idx < 0, -idx - 1, idx)[tri]
            P = V[vi] @ A[:3, :3].T + A[:3, 3]
            ln, lu, lm = (_kid(g, q) for q in ("LayerElementNormal", "LayerElementUV", "LayerElementMaterial"))
            if ln:
                N = _layer(ln, "Normals", "NormalsIndex", tri, vi, poly) @ np.linalg.inv(A[:3, :3])
                N /= np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]
            else:
                N = _flat(P)
            U = _layer(lu, "UV", "UVIndex", tri, vi, poly) if lu else np.zeros((len(P), 2))
            which = np.zeros(len(tri), int)
            if lm and _kid(lm, "MappingInformationType")[1][0] == b"ByPolygon":
                which = np.asarray(_kid(lm, "Materials")[1][0])[poly]
            for q in np.unique(which):
                w = which == q
                mat = mats[q] if q < len(mats) else None
                col = _p70(obj[mat]).get("DiffuseColor", [0.8, 0.8, 0.8]) if mat else [0.8, 0.8, 0.8]
                name = obj[mat][1][1].split(b"\x00")[0].decode("latin-1") if mat else ""
                out.append((m[1][1].split(b"\x00")[0].decode("latin-1"), (name, *(picture(mat) if mat else ("", None)), tuple(float(c) for c in col[:3])),
                            P[w], U[w], N[w]))
    return out


# ---------------------------------------------------------------- the file that Halo draws
def _lift(im, uv, goal=0.36):
    """Brighten a dark picture. ESA's are made for a renderer in which metal mirrors its surroundings; Halo's lamps do not do that."""
    from PIL import Image
    a = np.asarray(im, np.float32) / 255.0
    h, w = a.shape[:2]
    used = a[((1 - uv[::7, 1]) % 1 * (h - 1)).astype(int), (uv[::7, 0] % 1 * (w - 1)).astype(int)]
    mean = float(np.clip(used.mean(), 0.02, 1.0))
    if mean >= goal:
        return im
    return Image.fromarray((a ** max(np.log(goal) / np.log(mean), 0.45) * 255).astype(np.uint8))


def convert(key: str, model, textures=None, out=None, size: int = 2048) -> Path:
    """Write the .npz of the spacecraft `key` from the files of ESA: one part for each picture or colour."""
    from PIL import Image
    kind, rule = MODELS[key][1:3]
    parts = read_fbx(model) if kind == "fbx" else read_obj(model)
    zf = zipfile.ZipFile(textures) if textures else None
    names = [n for n in zf.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg")) and "__MACOSX" not in n and "swatch" not in n] if zf else []
    groups, inside = {}, {}
    for g, m, p, uv, n in parts:
        if kind == "fbx":
            pic = next((q for q in names if q.split("/")[-1].lower() == m[1].lower()), "") if m[1] else ""
            if m[2] is not None:
                pic = m[1]
                inside[pic] = m[2]
            col = m[3]
        else:
            word = next((t for part, t in rule if part.lower() in g.lower()), "")
            pic, col = next((q for q in names if word and word in q), ""), (0.8, 0.8, 0.8)
        groups.setdefault((pic, () if pic else tuple(col)), []).append((p, uv, n))
    allp = np.vstack([q[0] for L in groups.values() for q in L])
    mid, half = (allp.max(0) + allp.min(0)) / 2, (allp.max(0) - allp.min(0)).max() / 2
    d = {}
    for k, ((pic, col), L) in enumerate(groups.items()):
        rows = np.hstack([((np.vstack([q[0] for q in L]) - mid) / half), np.vstack([q[2] for q in L]), np.vstack([q[1] for q in L])]).astype(np.float32)
        u, inv = np.unique(rows, axis=0, return_inverse=True)
        d[f"p{k}_v"], d[f"p{k}_n"], d[f"p{k}_f"] = u[:, :3], u[:, 3:6], inv.reshape(-1, 3).astype(np.uint32)
        base = np.ones(3) if pic else np.clip(col, 0, 1)
        d[f"p{k}_c"] = np.tile((base * 255).astype(np.uint8), (len(u), 1))
        d[f"p{k}_mat"] = np.array([0.4, 0.5, 1.0, 0.0], np.float32)
        if pic:
            im = Image.open(io.BytesIO(inside.get(pic) or zf.read(pic))).convert("RGB")
            im.thumbnail((size, size))
            im = _lift(im, np.vstack([q[1] for q in L]))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=88)
            d[f"p{k}_tex"], d[f"p{k}_uv"] = np.frombuffer(buf.getvalue(), np.uint8), u[:, 6:8] * [1, -1] + [0, 1]
    out = Path(out) if out else path(key)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(tmp, n_parts=np.array([len(groups)], np.int32), credit=np.array(CREDIT), **d)
    tmp.replace(out)
    return out
