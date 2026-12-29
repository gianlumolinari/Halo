# Installing Halo (Linux, macOS, Windows)

Halo runs on Linux, macOS (Apple Silicon and Intel) and Windows 10/11. It needs OpenGL for the 3D views and compiles its Fortran kernels at install time.

---

## Option A: the Mac application

The [releases page](https://github.com/gianlumolinari/Halo/releases) has a `.dmg` for Macs with Apple silicon and macOS 11 or later. It needs neither conda nor Python. It is not code-signed: open the app once, then choose Open Anyway in System Settings, Privacy & Security (or run `xattr -dr com.apple.quarantine /Applications/Halo.app`). For Windows, Linux and Intel Macs, use option B.

---

## Option B: install from source with one command

This installs the desktop application and the Python library, editable for scripting.

### Linux (Ubuntu, Debian, Fedora, Arch)

```bash
git clone https://github.com/gianlumolinari/Halo.git
cd Halo
bash install_linux.sh
```

What `install_linux.sh` does:
1. Installs required system packages (`gfortran`, `meson`, `ninja`, `libgl1`, `libegl1`, `libxcb-cursor0`, `libxkbcommon0`).
2. Creates an isolated conda environment (`halo`) or Python `.venv`.
3. Compiles the Fortran kernels and installs Halo with the desktop application.
4. Downloads the SPICE kernels (DE440 ephemeris, 32 MB).
5. Registers a desktop application icon (**Halo**) and `~/.local/bin/halo-launcher` with automatic **Wayland → XCB** fallback so the 3D views do not render blank on Ubuntu 22.04/24.04 or Fedora Wayland.

Launch anytime from your Applications menu or run:
```bash
~/.local/bin/halo-launcher
```

### macOS (Apple Silicon & Intel)

```bash
git clone https://github.com/gianlumolinari/Halo.git
cd Halo
bash install_macos.sh --make-app
```

### Windows 10/11

Open PowerShell (Start menu, type "PowerShell"; not cmd) and paste:

```powershell
irm https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_windows.ps1 | iex
```

The script downloads Halo into `%USERPROFILE%\Halo`, installs Miniforge for the current user if no conda is found, creates the conda environment `halo` from `environment.yml`, compiles the Fortran kernels, downloads the SPICE kernels and puts a Halo shortcut on the Desktop. No administrator rights are needed. The first run takes 15 to 30 minutes, most of it downloading conda packages. Running it again updates Halo and reuses the environment.

From a downloaded copy of the repository the same script runs as:

```powershell
powershell -ExecutionPolicy Bypass -File .\install_windows.ps1
```

The shortcut starts `Halo.bat`, which activates the environment and keeps a minimised console window: if Halo fails to start, that window shows the error.

---

## Option C: the Python library alone

For scripts and notebooks, without the application and without Qt.

```bash
conda create -n halo -c conda-forge python=3.12 numpy scipy spiceypy h5py requests requests-cache meson meson-python ninja pkg-config gfortran pip git
conda activate halo
pip install --no-build-isolation git+https://github.com/gianlumolinari/Halo.git
halo kernels fetch        # the DE440 ephemeris, 32 MB
```

The ephemeris goes to the folder that `halo kernels status` prints; the environment variable `HALO_KERNELS` names another one, which several environments can share.

---

## Troubleshooting (Linux / macOS / Windows)

- **Windows: the shortcut opens and closes, or the 3D views are black:**
  Run `Halo.bat` from `%USERPROFILE%\Halo` and read the console message. Black 3D views usually mean an old or generic graphics driver: install the vendor's driver (Intel, AMD or NVIDIA).
- **Linux Wayland black 3D viewport or Qt platform error:**
  Halo's launcher automatically sets `QT_QPA_PLATFORM=xcb` on Wayland sessions. If launching manually via `python -m halo.gui`, run:
  ```bash
  QT_QPA_PLATFORM=xcb python -m halo.gui
  ```
- **Ubuntu 24.04 `Could not load the Qt platform plugin "xcb"`:**
  Install `sudo apt-get install -y libxcb-cursor0 libgl1 libegl1 libxkbcommon0`.
- **Linux Virtual Machine / headless GPU without OpenGL 3:**
  Force Mesa software rendering: `LIBGL_ALWAYS_SOFTWARE=1 ~/.local/bin/halo-launcher`.
- **Linux AppImage `dlopen(): error loading libfuse.so.2`:**
  Run `sudo apt-get install -y libfuse2`, OR run `./Halo-*.AppImage --appimage-extract-and-run` (no FUSE needed).
- **macOS Gatekeeper "Halo is damaged / unverified developer":**
  Run `xattr -dr com.apple.quarantine /Applications/Halo.app` once (until Apple Developer ID notarization is enabled on release builds).
