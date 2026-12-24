"""Small-Body Proximity Operations & Non-Gravitational Forces (Track 6E):
  * Homogeneous triaxial ellipsoid gravity (Carlson elliptic integrals)
  * Mascon gravity (potential, acceleration, gradient)
  * Werner–Scheeres (1996) constant-density polyhedron gravity + ``.obj`` loader
  * Surface slope & geopotential map
  * Comet Marsden non-gravitational acceleration (A1, A2, A3)
  * Yarkovsky diurnal semi-major axis drift
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

G_KM = 6.67430e-20  # km^3 / (kg s^2)


def mascon_gravity(r, positions, mus, *, gradient: bool = False):
    """Exact N-mascon potential [km²/s²], acceleration [km/s²], and optional (3×3) gradient."""
    r = np.asarray(r, float).reshape(3)
    pos = np.atleast_2d(np.asarray(positions, float))
    mus = np.asarray(mus, float)
    d = r - pos  # (N, 3)
    r2 = np.sum(d * d, axis=1)
    rn = np.sqrt(r2)
    r3 = r2 * rn
    U = float(np.sum(mus / rn))
    a = -np.sum((mus / r3)[:, None] * d, axis=0)
    if not gradient:
        return U, a
    r5 = r3 * r2
    G = np.zeros((3, 3))
    for k in range(len(mus)):
        G += (mus[k] / r5[k]) * (3.0 * np.outer(d[k], d[k]) - r2[k] * np.eye(3))
    return U, a, G


def triaxial_ellipsoid_accel(r, mu: float, a: float, b: float, c: float) -> np.ndarray:
    """Exact exterior gravitational acceleration [km/s²] of a constant-density
    triaxial ellipsoid with semi-axes ``a, b, c`` [km] via Carlson's ``elliprd``."""
    from scipy.optimize import brentq
    from scipy.special import elliprd
    x, y, z = [float(v) for v in np.asarray(r, float).reshape(3)]
    a2, b2, c2 = a * a, b * b, c * c
    f0 = x * x / a2 + y * y / b2 + z * z / c2 - 1.0
    if f0 <= 0.0:
        lam = 0.0
    else:
        hi = x * x + y * y + z * z
        lam = brentq(lambda s: x * x / (a2 + s) + y * y / (b2 + s) + z * z / (c2 + s) - 1.0, 0.0, hi)
    ax = -1.5 * mu * x * float(elliprd(b2 + lam, c2 + lam, a2 + lam)) / 3.0 * 3.0
    # Note: integral_lam^inf ds / ((a^2+s) sqrt((a^2+s)(b^2+s)(c^2+s))) = (2/3) * R_D(b^2+lam, c^2+lam, a^2+lam)
    # and for a sphere (a=b=c, lam=r^2-a^2): R_D(r^2, r^2, r^2) = 1/r^3 -> -(3/2)*mu*x*(2/3)/r^3 = -mu*x/r^3!
    ax = -mu * x * float(elliprd(b2 + lam, c2 + lam, a2 + lam))
    ay = -mu * y * float(elliprd(c2 + lam, a2 + lam, b2 + lam))
    az = -mu * z * float(elliprd(a2 + lam, b2 + lam, c2 + lam))
    return np.array([ax, ay, az])


def load_obj_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load triangulated Wavefront ``.obj`` surface mesh -> ``(verts (V,3), faces (F,3))``."""
    verts, faces = [], []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if ln.startswith("v "):
            verts.append([float(t) for t in ln.split()[1:4]])
        elif ln.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in ln.split()[1:]]
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])
    return np.array(verts, float), np.array(faces, int)


def list_shape_models() -> list[str]:
    """Return names of bundled offline NASA/ESA/JAXA minor-body shape models."""
    d = Path(__file__).resolve().parent / "data" / "shapes"
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.npz"))


def load_shape_model(name: str, *, scale_km: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Load a bundled minor-body shape model from ``halo/data/shapes/<name>.npz``.

    Returns ``(verts_km (V,3), faces (F,3), native_max_radius_km)``.
    """
    d = Path(__file__).resolve().parent / "data" / "shapes"
    p = d / f"{name.strip().lower()}.npz"
    if not p.is_file():
        raise FileNotFoundError(f"no bundled shape model {name!r}; available: {list_shape_models()}")
    with np.load(p) as z:
        v = z["verts"].astype(np.float64)
        f = z["faces"].astype(np.int64)
        r_km = float(z["scale_km"])
    s = r_km if scale_km is None else float(scale_km)
    return v * s, f, r_km


def icosphere_mesh(radius: float = 1.0, subdivisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Generate a closed outward-oriented triangular icosphere mesh (for testing & sizing)."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ], float)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], int)
    for _ in range(subdivisions):
        vlist = verts.tolist()
        cache = {}
        new_f = []

        def _mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = 0.5 * (np.array(vlist[i]) + np.array(vlist[j]))
                cache[key] = len(vlist)
                vlist.append(m.tolist())
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_f.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts, faces = np.array(vlist, float), np.array(new_f, int)
    verts = verts / np.linalg.norm(verts, axis=1, keepdims=True) * radius
    # Ensure outward orientation
    for k, (a, b, c) in enumerate(faces):
        n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
        if np.dot(n, verts[a]) < 0:
            faces[k] = [a, c, b]
    return verts, faces


def polyhedron_gravity(r, verts, faces, rho_kgm3: float) -> dict:
    """Werner & Scheeres (1996) exact constant-density polyhedron gravity.

    ``r`` and ``verts`` in km; ``rho_kgm3`` in kg/m³ (converted internally to kg/km³).
    Returns ``{potential, accel, laplacian_omega_f, volume_km3}``.
    """
    r = np.asarray(r, float).reshape(3)
    V = np.asarray(verts, float)
    F = np.asarray(faces, int)
    rho = rho_kgm3 * 1e9  # kg/km^3

    # Precompute face normals, centers, volume, and edge adjacency
    nf_list = []
    edges: dict[tuple[int, int], list[int]] = {}
    vol = 0.0
    for fi, (i, j, k) in enumerate(F):
        vi, vj, vk = V[i], V[j], V[k]
        cr = np.cross(vj - vi, vk - vi)
        nf = cr / np.linalg.norm(cr)
        nf_list.append(nf)
        vol += float(np.dot(vi, np.cross(vj, vk))) / 6.0
        for a, b in ((i, j), (j, k), (k, i)):
            key = (min(a, b), max(a, b))
            edges.setdefault(key, []).append(fi)

    U_edge = 0.0
    a_edge = np.zeros(3)
    for (a, b), flist in edges.items():
        if len(flist) != 2:
            continue
        fA, fB = flist
        va, vb = V[a], V[b]
        e_vec = vb - va
        el = float(np.linalg.norm(e_vec))
        e_hat = e_vec / el
        nA, nB = nf_list[fA], nf_list[fB]
        # Outward edge normals tangent to each face
        # For face A containing directed edge a->b, outward normal in face plane is e_hat x nA
        triA = F[fA].tolist()
        posA = triA.index(a)
        dirA = e_hat if triA[(posA + 1) % 3] == b else -e_hat
        neA = np.cross(dirA, nA)
        neB = np.cross(-dirA, nB)
        Ee = np.outer(nA, neA) + np.outer(nB, neB)
        ra = va - r
        rb = vb - r
        ram, rbm = float(np.linalg.norm(ra)), float(np.linalg.norm(rb))
        Le = math.log((ram + rbm + el) / max(ram + rbm - el, 1e-15))
        U_edge += float(ra @ Ee @ ra) * Le
        a_edge += (Ee @ ra) * Le

    U_face = 0.0
    a_face = np.zeros(3)
    om_sum = 0.0
    for fi, (i, j, k) in enumerate(F):
        ri, rj, rk = V[i] - r, V[j] - r, V[k] - r
        mi, mj, mk = float(np.linalg.norm(ri)), float(np.linalg.norm(rj)), float(np.linalg.norm(rk))
        num = float(np.dot(ri, np.cross(rj, rk)))
        den = mi * mj * mk + mi * float(np.dot(rj, rk)) + mj * float(np.dot(rk, ri)) + mk * float(np.dot(ri, rj))
        wf = 2.0 * math.atan2(num, den)
        om_sum += wf
        nf = nf_list[fi]
        Ff = np.outer(nf, nf)
        U_face += float(ri @ Ff @ ri) * wf
        a_face += (Ff @ ri) * wf

    U = 0.5 * G_KM * rho * (U_edge - U_face)
    a = -G_KM * rho * (a_edge - a_face)
    return dict(potential=float(U), accel=a, solid_angle_sum=float(om_sum), volume_km3=abs(vol))


def surface_slope_and_geopotential(verts, faces, rho_kgm3: float, omega_vec) -> dict:
    """Compute facet-center gravitational + centrifugal slope [deg] and geopotential."""
    om = np.asarray(omega_vec, float).reshape(3)
    V, F = np.asarray(verts, float), np.asarray(faces, int)
    # Approximate with central mass + small outward offset for speed on large meshes
    slopes, geopots = [], []
    for i, j, k in F:
        c = (V[i] + V[j] + V[k]) / 3.0
        n = np.cross(V[j] - V[i], V[k] - V[i]); n /= np.linalg.norm(n)
        res = polyhedron_gravity(c + 1e-4 * n, V, F, rho_kgm3)
        a_cent = -np.cross(om, np.cross(om, c))
        a_tot = res["accel"] + a_cent
        cos_s = float(np.clip(-np.dot(a_tot, n) / max(np.linalg.norm(a_tot), 1e-18), -1.0, 1.0))
        slopes.append(math.degrees(math.acos(cos_s)))
        geopots.append(res["potential"] + 0.5 * float(np.dot(np.cross(om, c), np.cross(om, c))))
    return dict(slopes_deg=np.array(slopes), geopotential=np.array(geopots))


def marsden_nongrav_accel(r_km, v_kms, A1: float, A2: float, A3: float = 0.0,
                          *, r0_au: float = 2.808, alpha: float = 0.111262, m: float = 2.15, n: float = 5.093, k: float = 4.6142) -> np.ndarray:
    """Marsden–Sekanina–Yeomans comet non-gravitational acceleration [km/s²].
    ``A1, A2, A3`` in ``AU/day²`` (radial, transverse, normal)."""
    from .constants import AU, DAY
    r = np.asarray(r_km, float)
    v = np.asarray(v_kms, float)
    r_au = float(np.linalg.norm(r)) / AU
    g = alpha * (r_au / r0_au) ** (-m) * (1.0 + (r_au / r0_au) ** n) ** (-k)
    r_hat = r / np.linalg.norm(r)
    h = np.cross(r, v); n_hat = h / np.linalg.norm(h)
    t_hat = np.cross(n_hat, r_hat)
    conv = AU / (DAY * DAY)  # (AU/day^2) -> km/s^2
    return g * conv * (A1 * r_hat + A2 * t_hat + A3 * n_hat)


def yarkovsky_dadt(a_au: float, e: float, obliquity_deg: float, diameter_km: float,
                   *, density_kgm3: float = 1300.0) -> float:
    """First-order empirical diurnal Yarkovsky drift ``da/dt`` [AU/Myr] scaled from Bennu/Golevka
    (Bennu reference: D ≈ 0.49 km, a ≈ 1.126 AU, obliquity ≈ 178° -> −1.9×10⁻³ AU/Myr)."""
    ref = 1.9e-3 * (0.49 / max(diameter_km, 1e-4)) * (1.126 / max(a_au, 0.1)) ** 2 * (1190.0 / max(density_kgm3, 100.0)) / max(1.0 - e * e, 0.1)
    return float(ref * math.cos(math.radians(obliquity_deg)))
