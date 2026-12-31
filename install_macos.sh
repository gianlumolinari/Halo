#!/bin/bash
# macOS installer for Halo (Apple silicon and Intel). It needs neither conda nor Homebrew.
#
# In Terminal:
#   curl -fsSL https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_macos.sh | bash
# Or from a copy of the repository:
#   bash install_macos.sh [--editable] [--dir=FOLDER]
#
# What it does: gets Halo from GitHub, a Python 3.12 of its own (with uv) and, to compile the numerical part, a Fortran
# compiler. All of this goes into one folder, ~/Halo, or into the copy of the repository. The compiler for C comes with
# Apple's Command Line Tools; if they are missing, macOS offers to install them. The application goes to ~/Applications.
# Nothing else on the Mac is changed, and nothing needs administrator rights except Apple's own tools.
# Running it again updates Halo.
#
#   --editable    changes in the copy of the repository act on the installed Halo at once
#   --dir=FOLDER  another folder than ~/Halo
#
# The file has to work with the bash 3.2 of macOS.
set -euo pipefail

SOURCE_URL="${HALO_SOURCE_URL:-https://github.com/gianlumolinari/Halo/archive/refs/heads/main.tar.gz}"
# GNU Fortran as conda-forge builds it, in one archive that works from any folder. The release scripts of SciPy (Intel) and
# MacPython (both) use the same files and state these checksums.
FORTRAN_URL="https://github.com/isuruf/gcc/releases/download/gcc-11.3.0-2"
FORTRAN_SHA_arm64="84364eee32ba843d883fb8124867e2bf61a0cd73b6416d9897ceff7b85a24604"
FORTRAN_SHA_x86_64="981367dd0ad4335613e91bbee453d60b6669f5d7e976d18c7bdb7f1966f26ae4"
PACKAGES=("PySide6-Essentials>=6.5" "pyqtgraph>=0.13.4" "PyOpenGL>=3.1" "pillow>=10" "matplotlib>=3.8" "contourpy>=1.2")

say() { printf '\n%s\n' "$*"; }
stop() { printf '\nThe installation of Halo stopped: %s\n' "$*" >&2; exit 1; }

# in a Terminal that runs under Rosetta, start the tools for Apple silicon and not those for Intel
native() { if [ "$ROSETTA" = 1 ]; then arch -arm64 "$@"; else "$@"; fi; }

download() {     # URL FILE. No --retry: with it, the curl of some versions of macOS reports success after a failed download
  local n
  for n in 1 2 3; do
    curl -fL --progress-bar -o "$2" "$1" && [ -s "$2" ] && return 0
    sleep 2
  done
  return 1
}

command_line_tools() {
  if ! xcode-select -p >/dev/null 2>&1; then
    say "Apple's Command Line Tools are missing. A window opens: choose Install there, and leave this one open."
    xcode-select --install >/dev/null 2>&1 || true
    local n=0
    until xcode-select -p >/dev/null 2>&1; do
      n=$((n + 1))
      [ $n -gt 720 ] && stop "the Command Line Tools were not installed within an hour. Install them with: xcode-select --install"
      sleep 5
    done
  fi
  # an Xcode whose licence is not accepted refuses to compile
  if ! xcrun clang --version >/dev/null 2>&1; then
    xcrun clang --version 2>&1 | head -5 >&2 || true
    stop "Apple's compiler does not start (see the message above). With Xcode, this helps: sudo xcodebuild -license accept"
  fi
}

compiles() {     # does this Fortran compiler make a program that runs?
  printf 'program t\n use omp_lib\n if (omp_get_max_threads() < 1) stop 1\nend program\n' > "$TMP/t.f90"
  native "$1" -fopenmp "$TMP/t.f90" -o "$TMP/t" >"$TMP/fortran.log" 2>&1 && native "$TMP/t" >>"$TMP/fortran.log" 2>&1
}

fortran() {      # sets FC
  local own="$TOOLS/gfortran-darwin-$ARCH-native" want f
  FC="$own/bin/gfortran"
  [ -x "$FC" ] && compiles "$FC" && return
  want="FORTRAN_SHA_$ARCH"
  if download "$FORTRAN_URL/gfortran-darwin-$ARCH-native.tar.gz" "$TMP/gfortran.tar.gz"; then
    [ "$(shasum -a 256 "$TMP/gfortran.tar.gz" | cut -d ' ' -f 1)" = "${!want}" ] || stop "the Fortran compiler was not downloaded correctly (its checksum is wrong)"
    tar -xzf "$TMP/gfortran.tar.gz" -C "$TOOLS"
    compiles "$FC" && return
  fi
  for f in /opt/homebrew/bin/gfortran /usr/local/bin/gfortran /opt/gfortran/bin/gfortran; do
    if [ -x "$f" ] && compiles "$f"; then FC="$f"; echo "Using $f"; return; fi
  done
  [ -s "$TMP/fortran.log" ] || stop "the Fortran compiler could not be downloaded from GitHub"
  cat "$TMP/fortran.log" >&2
  stop "no Fortran compiler works on this Mac (see the message above)"
}

main() {
  local editable=0 dir="" a here=""
  for a in "$@"; do
    case "$a" in
      --editable) editable=1 ;;
      --dir=*) dir="${a#*=}" ;;
      --make-app) ;;                      # the application is always made; the option of earlier versions is accepted
      *) stop "unknown option $a" ;;
    esac
  done
  [ "$(uname -s)" = Darwin ] || stop "this is the installer for macOS"
  [ "$(id -u)" != 0 ] || stop "start it without sudo"
  [ "$(sw_vers -productVersion | cut -d . -f 1)" -ge 12 ] || stop "Halo needs macOS 12 or later; this Mac has macOS $(sw_vers -productVersion)"
  [ $editable = 0 ] || [ -z "$dir" ] || stop "--editable and --dir do not go together"

  # only the tools of macOS and the ones below: another Python or compiler on this Mac must not get in the way
  export PATH="/usr/bin:/bin:/usr/sbin:/sbin"
  unset CC CXX FC F77 F90 CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS LDFLAGS PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX CPATH LIBRARY_PATH \
        DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH PKG_CONFIG_PATH SDKROOT DEVELOPER_DIR || true
  ROSETTA="$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)"
  ARCH="$(uname -m)"
  [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] && ARCH=arm64
  ARCH="${HALO_ARCH:-$ARCH}"

  # ---- 1. the source: the folder of this script, or a download
  TMP="$(mktemp -d)"
  trap 'rm -rf "${TMP:?}"' EXIT
  [ -n "${BASH_SOURCE[0]:-}" ] && here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if [ -n "$here" ] && [ -f "$here/pyproject.toml" ] && [ -d "$here/src/halo" ]; then
    SRC="$here"
    ROOT="${dir:-$here}"
    say "[1/5] Halo from $SRC"
  else
    [ $editable = 0 ] || stop "--editable needs a copy of the repository"
    ROOT="${dir:-$HOME/Halo}"
    SRC="$TMP/source"
    mkdir -p "$SRC"
    say "[1/5] Downloading Halo ..."
    { download "$SOURCE_URL" "$TMP/halo.tar.gz" && tar -xzf "$TMP/halo.tar.gz" -C "$SRC" --strip-components 1; } || stop "Halo could not be downloaded from GitHub"
  fi
  mkdir -p "$ROOT"
  ROOT="$(cd "$ROOT" && pwd)"
  TOOLS="$ROOT/.tools"
  ENV="$ROOT/env"
  mkdir -p "$TOOLS"

  # ---- 2. the compilers
  say "[2/5] Compilers ..."
  command_line_tools
  SDKROOT="$(xcrun --show-sdk-path)"
  export SDKROOT MACOSX_DEPLOYMENT_TARGET=11.0
  fortran

  # ---- 3. Python and the packages
  say "[3/5] Python 3.12 and the packages (about 200 MB; this can take several minutes) ..."
  export UV_CACHE_DIR="$TOOLS/cache" UV_PYTHON_INSTALL_DIR="$TOOLS/python" UV_PYTHON_INSTALL_BIN=0 UV_NO_CONFIG=1
  UV="$TOOLS/uv"
  { download https://astral.sh/uv/install.sh "$TMP/uv.sh" && env UV_UNMANAGED_INSTALL="$TOOLS" UV_PRINT_QUIET=1 sh "$TMP/uv.sh" </dev/null; } || stop "uv, which installs Python, could not be downloaded"
  native "$UV" venv --quiet --clear --managed-python --python "cpython-3.12-macos-$ARCH-none" "$ENV" </dev/null || stop "Python could not be installed"
  native "$UV" pip install --python "$ENV/bin/python" "${PACKAGES[@]}" </dev/null || stop "the packages could not be installed"

  # ---- 4. Halo
  say "[4/5] Compiling and installing Halo ..."
  # meson reads the names of the compilers like a shell does: a space in the folder needs a backslash
  FC="$(printf '%q' "$FC")"
  export FC CC=/usr/bin/clang
  if [ $editable = 1 ]; then
    native "$UV" pip install --quiet --python "$ENV/bin/python" "meson-python>=0.15" "meson>=1.1" ninja numpy </dev/null
    export PATH="$ENV/bin:$PATH"
    (cd "$SRC" && native "$UV" pip install --python "$ENV/bin/python" --no-build-isolation -Cbuild-dir=build/macos -e . </dev/null) || stop "Halo could not be compiled (see the messages above)"
  else
    (cd "$SRC" && native "$UV" pip install --python "$ENV/bin/python" --reinstall-package halo . </dev/null) || stop "Halo could not be compiled (see the messages above)"
  fi
  (cd "$TMP" && "$ENV/bin/python" -c "import halo, halo._kernels, halo.gui") || stop "Halo is installed but does not start"
  rm -rf "${TOOLS:?}/cache"
  if [ "$SRC" != "$ROOT" ]; then          # examples and notebooks, without touching files that are there already
    for a in examples notebooks; do mkdir -p "$ROOT/$a"; cp -Rn "$SRC/$a/" "$ROOT/$a/" 2>/dev/null || true; done
  fi
  (cd "$TMP" && "$ENV/bin/halo" kernels fetch) || echo "The ephemeris was not downloaded. The application offers it again when it starts."

  # ---- 5. the application
  say "[5/5] The application ..."
  "$ENV/bin/python" "$SRC/tools/make_macos_app.py" --update
  say "Done. Open Halo from the Applications folder of your home folder:  open ~/Applications/Halo.app"
  echo "Python with the library:  $ENV/bin/python"
}

main "$@"
