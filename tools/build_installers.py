"""Build standalone cross-platform desktop installers for Halo (macOS .dmg, Windows, Linux AppImage).

Usage
-----
    # Build standalone bundle via PyInstaller + OS installer (macOS .dmg / Windows / Linux AppImage)
    python tools/build_installers.py --target auto

    # Build a drag-and-drop macOS .dmg wrapping an existing or freshly generated Halo.app
    python tools/build_installers.py --target macos-dmg [--app ~/Applications/Halo.app] [--out dist/]
"""
from __future__ import annotations

import argparse
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_HALO = ROOT / "src" / "halo"


def _halo_version() -> str:
    try:
        import halo
        return halo.__version__
    except ImportError:
        raise SystemExit("install halo in this environment first")


def _spice_library(folder: Path) -> Path:
    """A copy of the CSPICE library under the name spiceypy looks for next to its own modules.

    spiceypy opens it by name while the program runs, so PyInstaller does not see that it is needed."""
    from spiceypy.utils.libspicehelper import libspice_path
    name = {"darwin": "libcspice.dylib", "win32": "cspice.dll"}.get(sys.platform, "libcspice.so")
    prefix = Path(sys.prefix)
    for f in (Path(libspice_path), prefix / "lib" / libspice_path, prefix / "Library" / "bin" / libspice_path):
        if f.is_file():
            return Path(shutil.copy(f.resolve(), folder / name))
    raise SystemExit(f"the CSPICE library was not found (spiceypy uses {libspice_path})")


def build_pyinstaller_bundle(out_dir: Path, include_kernels: bool = True) -> Path:
    """Package Halo into a standalone PyInstaller desktop bundle (no conda/terminal needed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        entry = td_p / "halo_entry.py"
        entry.write_text(
            "import ctypes, multiprocessing, os, sys\n"
            "for name in ('libGLdispatch.so.0', 'libOpenGL.so.0') if sys.platform.startswith('linux') else ():\n"
            "    try:                    # the library of the system, or else the copy in the package\n"
            "        ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)\n"
            "    except OSError:\n"
            "        ctypes.CDLL(os.path.join(sys._MEIPASS, 'opengl', name), mode=ctypes.RTLD_GLOBAL)\n"
            "if __name__ == '__main__':\n"
            "    multiprocessing.freeze_support()\n"
            "    from halo.gui import app\n"
            "    sys.exit(app.self_check() if '--check' in sys.argv else app.main())\n",
            encoding="utf-8",
        )
        sep = ";" if sys.platform.startswith("win") else ":"
        icon = {"darwin": "halo.icns", "win32": "icon.ico"}.get(sys.platform, "icon.png")
        cmd = [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", "--clean", "--windowed",
            "--name", "Halo",
            "--icon", str(SRC_HALO / "gui" / icon),
            "--distpath", str(out_dir),
            "--workpath", str(td_p / "build"),
            "--specpath", str(td_p),
            "--add-data", f"{SRC_HALO / 'data'}{sep}halo/data",
            "--add-data", f"{SRC_HALO / 'gui' / 'icon.png'}{sep}halo/gui",
            "--hidden-import", (
                "OpenGL.platform.darwin" if sys.platform == "darwin"
                else ("OpenGL.platform.win32" if sys.platform.startswith("win") else "OpenGL.platform.glx")
            ),
            "--add-binary", f"{_spice_library(td_p)}{sep}spiceypy/utils",
            "--collect-submodules", "halo",
            "--collect-submodules", "pyqtgraph.opengl",
            "--exclude-module", "pyqtgraph.examples",
            "--collect-data", "pyqtgraph",
        ]
        if sys.platform.startswith("linux"):
            # Qt needs these two; PyInstaller leaves them to the system, and not every distribution installs them
            for name in ("libGLdispatch.so.0", "libOpenGL.so.0"):
                copy = shutil.copy((Path(sys.prefix) / "lib" / name).resolve(), td_p / name)
                cmd += ["--add-data", f"{copy}{sep}opengl"]
        if include_kernels:
            kdir = ROOT / "kernels"
            for kname in ("naif0012.tls", "pck00011.tpc", "de440s.bsp"):
                kp = kdir / kname
                if kp.is_file():
                    cmd += ["--add-data", f"{kp}{sep}kernels"]
        if sys.platform == "darwin":
            cmd += ["--osx-bundle-identifier", "local.halo.app"]
        cmd.append(str(entry))
        # the modules are imported to list them, and a build machine may have no display
        subprocess.run(cmd, check=True, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    bundle = out_dir / ("Halo.app" if sys.platform == "darwin" else "Halo")
    if sys.platform == "darwin":
        # PyInstaller writes version 0.0.0; the signature covers this file, so the bundle is signed again (ad hoc)
        info = bundle / "Contents" / "Info.plist"
        with info.open("rb") as fh:
            d = plistlib.load(fh)
        d["CFBundleShortVersionString"] = d["CFBundleVersion"] = _halo_version()
        with info.open("wb") as fh:
            plistlib.dump(d, fh)
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(bundle)], check=True)
    check_bundle(bundle)
    return bundle


def check_bundle(bundle: Path) -> None:
    """Start the packaged application without a display: it opens every page and computes one connection."""
    exe = {"darwin": bundle / "Contents" / "MacOS" / "Halo", "win32": bundle / "Halo.exe"}.get(sys.platform, bundle / "Halo")
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "check.txt"
        env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "HALO_NO_WINDOW_STATE": "1", "HALO_CHECK_LOG": str(log)}
        r = subprocess.run([str(exe), "--check"], env=env, timeout=600)
        text = log.read_text(encoding="utf-8") if log.is_file() else "no report written"
    print(text)
    if r.returncode or "all right" not in text:
        raise SystemExit(f"the packaged application failed its self-check (exit code {r.returncode})")


def build_macos_dmg(app_path: Path, out_dir: Path) -> Path:
    """Wrap ``Halo.app`` + an ``/Applications`` symlink into a compressed drag-and-drop .dmg."""
    if sys.platform != "darwin":
        raise SystemExit("macOS .dmg creation requires macOS (hdiutil)")
    if not app_path.is_dir():
        raise SystemExit(f"App bundle not found: {app_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ver = _halo_version()
    arch = platform.machine() or "arm64"
    dmg_path = out_dir / f"Halo-{ver}-macOS-{arch}.dmg"
    if dmg_path.exists():
        dmg_path.unlink()
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td) / "Halo"
        stage.mkdir()
        shutil.copytree(app_path, stage / "Halo.app", symlinks=True)
        os.symlink("/Applications", stage / "Applications")
        subprocess.run(
            [
                "hdiutil", "create",
                "-volname", f"Halo {ver}",
                "-srcfolder", str(stage),
                "-ov", "-format", "UDZO",
                str(dmg_path),
            ],
            check=True,
        )
    print(f"Created macOS DMG installer: {dmg_path} ({dmg_path.stat().st_size / 1e6:.1f} MB)")
    return dmg_path


def build_linux_appimage(bundle_dir: Path, out_dir: Path) -> Path:
    """Wrap a PyInstaller Linux bundle into an AppImage (or .tar.gz fallback if appimagetool absent)."""
    ver = _halo_version()
    arch = platform.machine() or "x86_64"
    appdir = out_dir / "Halo.AppDir"
    if appdir.exists():
        shutil.rmtree(appdir)
    (appdir / "usr" / "bin").mkdir(parents=True)
    shutil.copytree(bundle_dir, appdir / "usr" / "bin" / "Halo", symlinks=True)
    shutil.copy2(SRC_HALO / "gui" / "icon.png", appdir / "halo.png")
    (appdir / "Halo.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Halo\n"
        "Comment=Trajectory design and three-body dynamics\n"
        "Exec=Halo\n"
        "Icon=halo\n"
        "Categories=Science;Astronomy;Education;\n",
        encoding="utf-8",
    )
    apprun = appdir / "AppRun"
    apprun.write_text(
        '#!/bin/sh\n'
        'HERE="$(dirname "$(readlink -f "$0")")"\n'
        'if [ -n "$WAYLAND_DISPLAY" ] && [ -z "$QT_QPA_PLATFORM" ]; then\n'
        '  export QT_QPA_PLATFORM=xcb\n'
        'fi\n'
        'exec "$HERE/usr/bin/Halo/Halo" "$@"\n',
        encoding="utf-8",
    )
    apprun.chmod(0o755)
    tool = shutil.which("appimagetool")
    if tool:
        out_img = out_dir / f"Halo-{ver}-Linux-{arch}.AppImage"
        env = {**os.environ, "APPIMAGE_EXTRACT_AND_RUN": "1", "ARCH": arch}
        res = subprocess.run([tool, str(appdir), str(out_img)], env=env)
        if res.returncode == 0 and out_img.is_file():
            print(f"Created Linux AppImage: {out_img}")
            return out_img
        print("appimagetool failed on this runner; falling back to portable .tar.gz archive")
    archive = Path(shutil.make_archive(str(out_dir / f"Halo-{ver}-Linux-{arch}"), "gztar", str(out_dir), "Halo"))
    print(f"Created Linux tarball: {archive}")
    return archive


def main():
    ap = argparse.ArgumentParser(description="Build Halo desktop installers (macOS DMG, Windows, Linux AppImage)")
    ap.add_argument("--target", choices=["auto", "pyinstaller", "macos-dmg"], default="auto")
    ap.add_argument("--app", type=Path, default=None, help="Existing Halo.app path for --target macos-dmg")
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--no-kernels", action="store_true", help="Do not embed SPICE kernels in standalone bundle")
    args = ap.parse_args()

    if args.target == "macos-dmg":
        app_path = args.app or (Path.home() / "Applications" / "Halo.app")
        build_macos_dmg(app_path, args.out)
        return

    bundle = build_pyinstaller_bundle(args.out, include_kernels=not args.no_kernels)
    if args.target == "pyinstaller":
        print("Built PyInstaller bundle:", bundle)
        return
    if sys.platform == "darwin":
        build_macos_dmg(bundle, args.out)
    elif sys.platform.startswith("linux"):
        build_linux_appimage(bundle, args.out)
    else:
        ver = _halo_version()
        zpath = Path(shutil.make_archive(str(args.out / f"Halo-{ver}-Windows-x64"), "zip", str(args.out), "Halo"))
        print(f"Created Windows portable archive: {zpath} (compile packaging/halo.iss with Inno Setup for Halo-Setup.exe)")


if __name__ == "__main__":
    main()
