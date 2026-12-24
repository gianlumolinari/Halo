"""Convert an uncompressed .glb into the mesh archive the app draws (data/models/KEY.npz).

    python tools/glb_to_npz.py KEY model.glb [max texture size]

One part per material: vertices, normals, base colour, triangles and, where the
material has one, its base-colour texture (JPEG). The model is centred and
scaled so that its longest side runs from -1 to 1. Files compressed with Draco
must be exported again without it first (Blender does this).
"""
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "src" / "halo" / "data" / "models"
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def convert(key, path, tmax=1024):
    raw = Path(path).read_bytes()
    n = struct.unpack("<I", raw[12:16])[0]
    j = json.loads(raw[20:20 + n])
    if "KHR_draco_mesh_compression" in j.get("extensionsRequired", []):
        raise SystemExit(f"{path}: Draco-compressed; export it without compression first")
    blob = raw[20 + n + 8:]

    def view(i):
        v = j["bufferViews"][i]
        return blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]], v.get("byteStride")

    def acc(i):
        a = j["accessors"][i]
        t, c = np.dtype(CT[a["componentType"]]), NC[a["type"]]
        b, stride = view(a["bufferView"])
        o = a.get("byteOffset", 0)
        if stride and stride != t.itemsize * c:
            return np.stack([np.frombuffer(b, t, c, o + k * stride) for k in range(a["count"])])
        return np.frombuffer(b, t, a["count"] * c, o).reshape(a["count"], c)

    def local(nd):
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T
        M = np.eye(4)
        x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
        M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * nd.get("scale", [1, 1, 1])
        M[:3, 3] = nd.get("translation", [0, 0, 0])
        return M

    parts = {}

    def walk(i, M):
        nd = j["nodes"][i]
        M = M @ local(nd)
        if "mesh" in nd:
            for p in j["meshes"][nd["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                at = p["attributes"]
                V = acc(at["POSITION"]) @ M[:3, :3].T + M[:3, 3]
                F = acc(p["indices"]).astype(np.uint32).reshape(-1, 3) if "indices" in p else np.arange(len(V), dtype=np.uint32).reshape(-1, 3)
                if "NORMAL" in at:
                    N = acc(at["NORMAL"]) @ np.linalg.inv(M[:3, :3])
                else:
                    N = np.zeros_like(V)
                    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
                    for k in range(3):
                        np.add.at(N, F[:, k], fn)
                N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
                uv = acc(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at else None
                parts.setdefault(p.get("material", -1), []).append((V, N, F, uv))
        for c in nd.get("children", []):
            walk(c, M)

    for r in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    allv = np.vstack([q[0] for L in parts.values() for q in L])
    mid, half = (allv.max(0) + allv.min(0)) / 2, (allv.max(0) - allv.min(0)).max() / 2
    out, tris = {}, 0
    for k, (mi, L) in enumerate(parts.items()):
        mat = j["materials"][mi] if mi >= 0 else {}
        pbr = mat.get("pbrMetallicRoughness", {})
        base = np.array(pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0]))[:3]
        off = np.cumsum([0] + [len(q[0]) for q in L[:-1]])
        out[f"p{k}_v"] = ((np.vstack([q[0] for q in L]) - mid) / half).astype(np.float32)
        out[f"p{k}_n"] = np.vstack([q[1] for q in L]).astype(np.float32)
        out[f"p{k}_f"] = np.vstack([q[2] + o for q, o in zip(L, off)]).astype(np.uint32)
        out[f"p{k}_c"] = np.tile((np.clip(base, 0, 1) * 255).astype(np.uint8), (len(out[f"p{k}_v"]), 1))
        out[f"p{k}_mat"] = np.array([pbr.get("metallicFactor", 1.0) if "metallicRoughnessTexture" not in pbr else 0.4,
                                     pbr.get("roughnessFactor", 1.0) if "metallicRoughnessTexture" not in pbr else 0.5,
                                     float(mat.get("doubleSided", True)), 0.0], np.float32)
        tris += len(out[f"p{k}_f"])
        if "baseColorTexture" in pbr and all(q[3] is not None for q in L):
            im = j["images"][j["textures"][pbr["baseColorTexture"]["index"]]["source"]]
            im = Image.open(io.BytesIO(view(im["bufferView"])[0])).convert("RGB")
            im.thumbnail((tmax, tmax))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=86)
            out[f"p{k}_tex"] = np.frombuffer(buf.getvalue(), np.uint8)
            out[f"p{k}_uv"] = np.vstack([q[3] for q in L])
    path = OUT / f"{key}.npz"
    np.savez_compressed(path, n_parts=np.array([len(parts)], np.int32), **out)
    print(f"{key}: {tris} triangles, {len(parts)} materials, {sum('_tex' in k for k in out)} textures, {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1024)
