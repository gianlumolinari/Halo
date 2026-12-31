"""Create the macOS application bundle: ~/Applications/Halo.app.

    python tools/make_macos_app.py [--dest DIR] [--replace | --update]

Run it with the Python of the environment that has halo installed. By
default the app starts the desktop application (`halo-gui`, PySide6 +
pyqtgraph; needs `pip install -e .[gui]` or the conda-forge packages). Output goes to
~/Library/Logs/halo.log. --replace moves an
existing bundle to the Trash first; the Dock entry refers to the path and
keeps working. --update writes into an existing bundle that this script made
(the installer uses it); any other one is left alone. The bundle is a shell script plus an icon; it is not signed,
and it uses the source tree through the editable install, so it follows code
changes. Re-run after moving the environment.
"""
from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

NAME = "Halo"
BUNDLE_ID = "local.halo.app"


def _is_ours(app: Path, bundle_id: str) -> bool:
    try:
        with open(app / "Contents" / "Info.plist", "rb") as f:
            return plistlib.load(f).get("CFBundleIdentifier") == bundle_id and (app / "Contents" / "MacOS" / "halo-launcher").exists()
    except (OSError, plistlib.InvalidFileException):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=Path.home() / "Applications")
    ap.add_argument("--name", default=NAME, help="Application display/bundle name (default: Halo)")
    ap.add_argument("--bundle-id", default=BUNDLE_ID, help="CFBundleIdentifier")
    ap.add_argument("--replace", action="store_true", help="move an existing bundle to the Trash first")
    ap.add_argument("--update", action="store_true", help="write into an existing bundle that this script made")
    a = ap.parse_args()
    app_name = a.name
    bundle_id = a.bundle_id
    env_bin = Path(sys.prefix) / "bin"
    tool = "halo-gui"
    exe = env_bin / tool
    if not exe.exists():
        raise SystemExit(f"{exe} not found: install halo in this environment first (pip install -e .)")
    app = a.dest / f"{app_name}.app"
    if app.exists() and a.update and _is_ours(app, bundle_id):
        pass
    elif app.exists():
        if not a.replace:
            raise SystemExit(f"{app} exists; use --replace (moves it to the Trash) to rebuild it")
        subprocess.run(["trash", str(app)] if Path("/usr/bin/trash").exists() else
                       ["osascript", "-e", f'tell application "Finder" to delete POSIX file "{app}"'], check=True)
    macos, res = app / "Contents" / "MacOS", app / "Contents" / "Resources"
    macos.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    launcher = macos / "halo-launcher"
    args = ""
    log_file = f"{app_name.lower().replace(' ', '_')}.log"
    launcher.write_text(f"""#!/bin/bash
# {app_name}: starts {tool} from {sys.prefix}
export PATH="{env_bin}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HALO_ICON="$(dirname "$0")/../Resources/icon.png"
export HALO_APP_NAME="{app_name}"
mkdir -p "$HOME/Library/Logs"
exec "{exe}" {args} >> "$HOME/Library/Logs/{log_file}" 2>&1
""")
    launcher.chmod(0o755)
    gui = Path(__file__).resolve().parents[1] / "src" / "halo" / "gui"          # drawn by tools/make_logo.py
    for name in ("halo.icns", "icon.png"):
        shutil.copy2(gui / name, res / name)
    try:
        import halo
        ver = getattr(halo, "__version__", "0.2.0")
    except Exception:
        ver = "0.2.0"
    info = {
        "CFBundleName": app_name, "CFBundleDisplayName": app_name, "CFBundleIdentifier": bundle_id,
        "CFBundleExecutable": launcher.name, "CFBundleIconFile": "halo.icns", "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": ver, "CFBundleVersion": ver, "LSMinimumSystemVersion": "12.0",
        # the executable is a script, which names no architecture: without this, macOS may ask for Rosetta on Apple silicon
        "LSArchitecturePriority": ["arm64", "x86_64"],
        "NSHighResolutionCapable": True,
    }
    with open(app / "Contents" / "Info.plist", "wb") as f:
        plistlib.dump(info, f)
    os.utime(app)                       # refresh the Finder icon cache
    print(f"created {app}")


if __name__ == "__main__":
    main()
