#!/usr/bin/env bash
# Linux installer for Halo (Ubuntu/Debian, Fedora, Arch)
# Usage: bash install_linux.sh [--no-system-deps] [--env-name=halo]
set -euo pipefail

ENV_NAME="halo"
SKIP_SYS_DEPS=0
for arg in "$@"; do
  case "$arg" in
    --no-system-deps) SKIP_SYS_DEPS=1 ;;
    --env-name=*) ENV_NAME="${arg#*=}" ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "=== Halo Linux Installer ==="
echo "Source directory: $ROOT_DIR"

# 1. Install system OpenGL / Qt XCB / Fortran compiler prerequisites
if [ "$SKIP_SYS_DEPS" -eq 0 ]; then
  if command -v apt-get >/dev/null 2>&1; then
    echo "[1/5] Checking Debian/Ubuntu system libraries (gfortran, Qt6 XCB, OpenGL)..."
    sudo apt-get update -qq
    sudo apt-get install -y \
      gfortran gcc g++ meson ninja-build pkg-config \
      libgl1 libegl1 libxcb-cursor0 libxkbcommon0 libxcb-xinerama0 \
      libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 \
      libdbus-1-3 libfontconfig1
  elif command -v dnf >/dev/null 2>&1; then
    echo "[1/5] Checking Fedora/RHEL system libraries..."
    sudo dnf install -y gcc-gfortran gcc-c++ meson ninja-build \
      mesa-libGL mesa-libEGL xcb-util-cursor libxkbcommon fontconfig
  elif command -v pacman >/dev/null 2>&1; then
    echo "[1/5] Checking Arch Linux system libraries..."
    sudo pacman -S --needed --noconfirm gcc-fortran meson ninja \
      mesa xcb-util-cursor libxkbcommon fontconfig
  else
    echo "[1/5] Unknown package manager — ensure gfortran, meson, ninja, libGL, and libxcb-cursor are installed."
  fi
fi

# 2. Create isolated Python environment (prefer mamba/conda, fallback to python3 -m venv)
PY_BIN=""
if command -v mamba >/dev/null 2>&1 || command -v conda >/dev/null 2>&1; then
  CONDA_CMD="$(command -v mamba || command -v conda)"
  echo "[2/5] Creating/updating conda environment '$ENV_NAME' (Python 3.12)..."
  CONDA_BASE="$(conda info --base)"
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    "$CONDA_CMD" env create -n "$ENV_NAME" -f "$ROOT_DIR/environment.yml"
  fi
  # Conda compiler hooks may read unset variables such as AR.
  set +u
  conda activate "$ENV_NAME"
  set -u
  PY_BIN="$(command -v python)"
else
  VENV_DIR="$ROOT_DIR/.venv"
  echo "[2/5] Conda not found; using Python venv at $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  pip install --upgrade pip meson meson-python ninja numpy scipy
  PY_BIN="$VENV_DIR/bin/python"
fi

# 3. Build compiled Fortran kernels + install Halo + GUI dependencies
echo "[3/5] Compiling the Fortran kernels and installing Halo..."
cd "$ROOT_DIR"
"$PY_BIN" -m pip install --no-build-isolation -e ".[gui]" -Cbuild-dir=build

# 4. Fetch core NAIF SPICE DE440 kernels (cached in ./kernels)
echo "[4/5] Downloading the SPICE kernels..."
"$PY_BIN" -m halo.cli kernels fetch || \
  echo "  (Kernel download skipped or offline — Halo will download on demand when online.)"

# 5. Create Linux desktop launcher (~/.local/share/applications/halo.desktop) & wrapper
echo "[5/5] Installing desktop menu entry & launcher wrapper..."
mkdir -p "$HOME/.local/bin" "$HOME/.local/share/applications" "$HOME/.local/share/icons/hicolor/256x256/apps"
cp -f "$ROOT_DIR/src/halo/gui/icon.png" "$HOME/.local/share/icons/hicolor/256x256/apps/halo.png"

cat > "$HOME/.local/bin/halo-launcher" <<EOF
#!/usr/bin/env bash
if [ -n "\${WAYLAND_DISPLAY:-}" ] && [ -z "\${QT_QPA_PLATFORM:-}" ]; then
  export QT_QPA_PLATFORM=xcb
fi
exec "$PY_BIN" -m halo.gui "\$@"
EOF
chmod +x "$HOME/.local/bin/halo-launcher"

cat > "$HOME/.local/share/applications/halo.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Halo
Comment=Astrodynamics & Mission Design Workbench
Exec=$HOME/.local/bin/halo-launcher
Icon=halo
Terminal=false
Categories=Science;Astronomy;Education;
EOF

# Self-check
echo ""
echo "=== Verifying installation ==="
"$PY_BIN" - <<'PY'
import halo, halo._kernels
from halo.models import CR3BP, ER3BP, BCP
m = CR3BP.system("earth-moon")
print(f"OK: Halo v{halo.__version__} | Fortran kernel loaded | Earth-Moon mu={m.mu:.8f}")
PY

echo ""
echo "Done! Launch Halo from your Applications menu or run:"
echo "  $HOME/.local/bin/halo-launcher"
