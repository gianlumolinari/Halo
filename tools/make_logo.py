"""Write the icon files in src/halo/gui from the two drawings of the logo: icon.png, icon.ico and, on macOS, halo.icns.

The drawings are icon.svg and, for the small sizes (up to 64 pixels), icon-small.svg with fewer and thicker lines.
They show halo orbits and the Moon.
"""
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PIL import Image
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets

GUI = Path(__file__).resolve().parents[1] / "src" / "halo" / "gui"


def picture(drawing, n):
    """The drawing with n by n pixels, drawn four times larger and reduced."""
    big = QtGui.QImage(4 * n, 4 * n, QtGui.QImage.Format_ARGB32_Premultiplied)
    big.fill(0)
    p = QtGui.QPainter(big)
    p.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
    QtSvg.QSvgRenderer(str(GUI / drawing)).render(p)
    p.end()
    buffer = QtCore.QBuffer()
    buffer.open(QtCore.QIODevice.WriteOnly)
    big.save(buffer, "PNG")
    return Image.open(io.BytesIO(bytes(buffer.data()))).convert("RGBA").resize((n, n), Image.LANCZOS)


def main(out=GUI):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])  # noqa: F841 (Qt needs it alive)

    def at(n):
        return picture("icon-small.svg" if n <= 64 else "icon.svg", n)
    at(512).save(out / "icon.png")
    sizes = [256, 128, 64, 48, 32, 24, 16]
    first, *rest = [at(n) for n in sizes]
    first.save(out / "icon.ico", sizes=[(n, n) for n in sizes], append_images=rest)
    if sys.platform == "darwin":
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "icon.iconset"
            folder.mkdir()
            for n in (16, 32, 128, 256, 512):
                at(n).save(folder / f"icon_{n}x{n}.png")
                at(2 * n).save(folder / f"icon_{n}x{n}@2x.png")
            subprocess.run(["iconutil", "-c", "icns", str(folder), "-o", str(out / "halo.icns")], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else GUI)
