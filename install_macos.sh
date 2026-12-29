#!/usr/bin/env bash
# macOS installer for Halo (Apple Silicon & Intel)
# Usage: bash install_macos.sh [--make-app] [--env-name halo]
set -euo pipefail

ENV_NAME="halo"
MAKE_APP=0
for arg in "$@"; do
  case "$arg" in
    --make-app) MAKE_APP=1 ;;
    --env-name=*) ENV_NAME="${arg#*=}" ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "=== Halo macOS Installer ==="

if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda env create -n "$ENV_NAME" -f "$ROOT_DIR/environment.yml"
  fi
  # Conda compiler hooks may read unset variables such as AR.
  set +u
  conda activate "$ENV_NAME"
  set -u
  PY_BIN="$(command -v python)"
else
  if ! command -v gfortran >/dev/null 2>&1; then
    if command -v brew >/dev/null 2>&1; then
      echo "[1/4] Installing gfortran via Homebrew (brew install gcc)..."
      brew install gcc
    else
      echo "ERROR: gfortran not found. Install Homebrew (https://brew.sh) and run: brew install gcc"
      exit 1
    fi
  fi
  VENV_DIR="$ROOT_DIR/.venv"
  python3 -m venv "$VENV_DIR"
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  pip install --upgrade pip meson meson-python ninja numpy scipy
  PY_BIN="$VENV_DIR/bin/python"
fi

echo "[2/4] Compiling the Fortran kernels and installing Halo..."
cd "$ROOT_DIR"
"$PY_BIN" -m pip install --no-build-isolation -e ".[gui]" -Cbuild-dir=build

echo "[3/4] Downloading the SPICE kernels..."
"$PY_BIN" -m halo.cli kernels fetch || true

if [ "$MAKE_APP" -eq 1 ]; then
  echo "[4/4] Building ~/Applications/Halo.app bundle..."
  "$PY_BIN" tools/make_macos_app.py
fi

"$PY_BIN" -c "import halo, halo._kernels; print(f'OK: Halo v{halo.__version__} ready!')"
echo "Launch Halo with: $PY_BIN -m halo.gui"
