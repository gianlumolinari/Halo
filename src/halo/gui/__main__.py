"""python -m halo.gui  /  halo-gui: start the desktop application."""
import os
import sys


def _prepare_platform():
    # On Linux Wayland sessions, PySide6 + PyOpenGL QOpenGLWidget can render blank
    # or fail to initialize a GL context unless Qt uses the XCB (XWayland) backend.
    if (
        sys.platform.startswith("linux")
        and os.environ.get("WAYLAND_DISPLAY")
        and not os.environ.get("QT_QPA_PLATFORM")
    ):
        os.environ["QT_QPA_PLATFORM"] = "xcb"


def main(argv=None):
    from importlib.util import find_spec
    missing = [n for n in ("PySide6", "pyqtgraph", "OpenGL", "PIL", "matplotlib") if find_spec(n) is None]
    if missing:
        print("The desktop app needs " + ", ".join(missing).replace("OpenGL", "PyOpenGL").replace("PIL", "pillow")
              + '. Install it with:  pip install "halo[gui] @ git+https://github.com/gianlumolinari/Halo.git"\n'
              "or use the installers on https://github.com/gianlumolinari/Halo/releases. The library works without it.", file=sys.stderr)
        return 1
    _prepare_platform()
    from .app import main as run
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
