"""Draw the logo and write the icon files in src/halo/gui: icon.svg, icon.png, icon.ico and, on macOS, halo.icns.

The curves are computed orbits of the Earth-Moon problem: members of the L2 halo family in turquoise, and one of
them, 70 % as tall as the tallest, in blue. The Moon is drawn larger than it is, with NASA's map (textures/ATTRIBUTION.md) and
its near side to the front. Small icons have fewer and thicker lines, and a larger Moon.
"""
import base64
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PIL import Image
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets

from halo import manifold_links
from halo.models import CR3BP

GUI = Path(__file__).resolve().parents[1] / "src" / "halo" / "gui"
BLUE, TURQUOISE, DEEP, GAP = "#2f7dff", "#3fe0d0", "#1f7f9c", "#0b1a2b"
CHOSEN = 0.7                                                       # height of the blue orbit; the tallest one has 1
AZIMUTH, ELEVATION, ROLL = np.radians([-132, 14, -10])
#        lines, size, width of the family, of the blue orbit, radius of the Moon
LARGE, MEDIUM, SMALL = (7, 700, 11, 36, 104), (4, 720, 18, 52, 116), (2, 740, 34, 84, 136)


def orbits():
    """Positions from the Moon of the family up to its tallest member, above the plane."""
    m = CR3BP.system("earth-moon")
    moon = np.array([1 - m.mu, 0, 0])

    def points(po):
        p = po.states(361).x[:, :3] - moon
        return p * [1, 1, np.sign(p[np.argmax(abs(p[:, 2])), 2])]
    family = manifold_links.family(m, "L2", "halo (south)", n=60)
    H = [points(p) for p in getattr(family, "members", family)]
    height = np.array([np.ptp(h[:, 2]) for h in H])
    last = int(np.argmax(height)) + 1
    return H[:last], height[:last]


def project(p):
    ca, sa, ce, se, cr, sr = (f(x) for x in (AZIMUTH, ELEVATION, ROLL) for f in (np.cos, np.sin))
    x, y = p @ [-sa, ca, 0], p @ [-se * ca, -se * sa, ce]
    return np.c_[x * cr - y * sr, x * sr + y * cr]


def globe(body="moon", n=416, longitude=0.0, latitude=0.0, contrast=1.0, dark=0.25, bright=0.95):
    """The body as a picture of n by n pixels, transparent outside: its map on a sphere, lit from the upper left."""
    img = Image.open(GUI.parent / "data" / "textures" / f"{body}.jpg").convert("RGB")
    tex = np.asarray(img, float) / 255.0
    h, w, _ = tex.shape
    x, y = np.meshgrid(*[(np.arange(2 * n) + 0.5) / n - 1] * 2)
    r2 = x**2 + y**2
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    c, s = np.cos(np.radians(latitude)), np.sin(np.radians(latitude))
    up, front = -y * c + z * s, z * c + y * s
    u = (np.arctan2(x, front) / (2 * np.pi) + 0.5 + longitude / 360) % 1 * w - 0.5
    v = np.clip((0.5 - np.arcsin(np.clip(up, -1, 1)) / np.pi) * h - 0.5, 0, h - 1.001)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = (u - i)[..., None], (v - j)[..., None]
    col = ((1 - a) * tex[j, i % w] + a * tex[j, (i + 1) % w]) * (1 - b) + ((1 - a) * tex[j + 1, i % w] + a * tex[j + 1, (i + 1) % w]) * b
    inside = r2 <= 1
    mean = col[inside].mean(0)
    col = mean + contrast * (col - mean)
    col *= bright / np.percentile(col[inside].max(-1), 97)
    light = np.clip(-0.42 * x - 0.46 * y + 0.78 * z, 0, 1)[..., None]
    col = np.clip(col * (dark + 1.15 * light), 0, 1)
    out = Image.fromarray(np.dstack([np.round(255 * col), 255 * inside]).astype(np.uint8), "RGBA")
    return out.resize((n, n), Image.LANCZOS)


def simplify(p, tol=0.35):
    """Douglas-Peucker: drop the points that lie within tol of the line."""
    keep, stack = np.zeros(len(p), bool), [(0, len(p) - 1)]
    keep[[0, -1]] = True
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d, w = p[b] - p[a], p[a + 1:b] - p[a]
        n = np.hypot(*d)
        e = abs(d[0] * w[:, 1] - d[1] * w[:, 0]) / n if n > 1e-9 else np.hypot(*w.T)
        k = int(np.argmax(e))
        if e[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return p[keep]


def svg(style, data, moon):
    lines, size, thin, thick, radius = style
    H, height = data

    def member(f):
        return project(H[int(np.argmin(abs(height - f * height[-1])))])
    shown = np.linspace(0.1, 1, lines)
    chosen = member(CHOSEN)
    every = np.vstack([*(member(f) for f in shown), chosen])
    lo, hi = every.min(0), every.max(0)
    scale, centre = size / (hi - lo).max() * np.array([1, -1]), (lo + hi) / 2

    def stroke(p, colour, width, opacity=1.0):
        q = simplify(512 + scale * (p - centre))
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in q) + " Z"
        return (f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" '
                f'stroke-opacity="{opacity:.2f}"/>')
    rgb = [np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (DEEP, TURQUOISE)]
    body = ""
    for f in shown:
        if abs(f - CHOSEN) < 0.01:
            continue
        t = (f - shown[0]) / (1 - shown[0])
        colour = "#%02x%02x%02x" % tuple(np.round(rgb[0] + (rgb[1] - rgb[0]) * t).astype(int))
        body += stroke(member(f), colour, thin, 0.55 + 0.45 * t)
    body += stroke(chosen, GAP, thick + 22) + stroke(chosen, BLUE, thick)
    x, y = 512 - scale * centre
    body += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius + 14}" fill="{GAP}"/>'
    buffer = io.BytesIO()
    moon.save(buffer, "PNG", optimize=True)
    body += (f'<image x="{x - radius:.1f}" y="{y - radius:.1f}" width="{2 * radius}" height="{2 * radius}" '
             f'xlink:href="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"/>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1024 1024"><defs>'
            '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#12304a"/>'
            '<stop offset="1" stop-color="#081322"/></linearGradient></defs>'
            f'<rect x="100" y="100" width="824" height="824" rx="185" fill="url(#sky)"/>{body}</svg>\n')


def picture(text, n):
    """The drawing with n by n pixels, drawn four times larger and reduced."""
    big = QtGui.QImage(4 * n, 4 * n, QtGui.QImage.Format_ARGB32_Premultiplied)
    big.fill(0)
    p = QtGui.QPainter(big)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    QtSvg.QSvgRenderer(QtCore.QByteArray(text.encode())).render(p)
    p.end()
    buffer = QtCore.QBuffer()
    buffer.open(QtCore.QIODevice.WriteOnly)
    big.save(buffer, "PNG")
    return Image.open(io.BytesIO(bytes(buffer.data()))).convert("RGBA").resize((n, n), Image.LANCZOS)


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])  # noqa: F841 (Qt needs it alive)
    data = orbits()
    large = svg(LARGE, data, globe(contrast=1.3))
    medium = svg(MEDIUM, data, globe(contrast=1.1, dark=0.4, bright=1.1))
    small = svg(SMALL, data, globe(contrast=0.7, dark=0.55, bright=1.2))

    def at(n):
        return picture(small if n <= 32 else medium if n <= 64 else large, n)
    (GUI / "icon.svg").write_text(large, encoding="utf-8")
    at(512).save(GUI / "icon.png")
    sizes = [256, 128, 64, 48, 32, 24, 16]
    first, *rest = [at(n) for n in sizes]
    first.save(GUI / "icon.ico", sizes=[(n, n) for n in sizes], append_images=rest)
    if sys.platform == "darwin":
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "icon.iconset"
            folder.mkdir()
            for n in (16, 32, 128, 256, 512):
                at(n).save(folder / f"icon_{n}x{n}.png")
                at(2 * n).save(folder / f"icon_{n}x{n}@2x.png")
            subprocess.run(["iconutil", "-c", "icns", str(folder), "-o", str(GUI / "halo.icns")], check=True)


if __name__ == "__main__":
    main()
