# Installing Halo (Linux, macOS, Windows)

Halo runs on Linux, macOS 12 or later (Apple Silicon and Intel) and Windows 10/11. It needs OpenGL for the 3D views and compiles its Fortran kernels at install time.

---

## Install from source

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

### macOS 12 or later (Apple Silicon & Intel)

Open Terminal and paste:

```bash
curl -fsSL https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_macos.sh | bash
```

It needs neither Conda nor Homebrew, and it changes no Python and no compiler that is already on the Mac. It was tested on Apple silicon with macOS 27; for Intel Macs it takes the corresponding files, which was not tested. What `install_macos.sh` does:

1. Downloads Halo from GitHub.
2. Checks for Apple's Command Line Tools, which contain the C compiler. If they are missing, macOS opens a window that offers to install them, and the script waits. This step is the only one that may ask for a password.
3. Downloads [GNU Fortran](https://github.com/isuruf/gcc/releases/tag/gcc-11.3.0-2) (about 25 MB) and compares its checksum. If the download is not possible, a `gfortran` of Homebrew or of the R project is used.
4. Gets Python 3.12 and the packages with [uv](https://docs.astral.sh/uv/).
5. Compiles the Fortran kernels, installs Halo and downloads the SPICE kernels (DE440 ephemeris, 32 MB) into `~/Library/Application Support/halo`.
6. Creates `~/Applications/Halo.app`.

This takes a few minutes, downloads about 350 MB and needs about 800 MB on the disk. Everything except the application and the SPICE kernels is in the folder `~/Halo`: the environment in `env`, the compiler and Python in the hidden folder `.tools`, and copies of the examples and notebooks. The application needs this folder. Running the command again updates Halo; examples and notebooks that are already there are not overwritten.

For your own scripts, use `~/Halo/env/bin/python`, or activate the environment:

```bash
source ~/Halo/env/bin/activate
```

From a copy of the repository the same script installs that copy. With `--editable`, changes in `src/halo` take effect at once:

```bash
git clone https://github.com/gianlumolinari/Halo.git
cd Halo
bash install_macos.sh --editable
```

To remove Halo, move `~/Halo`, `~/Applications/Halo.app` and `~/Library/Application Support/halo` to the Trash.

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

For scripts and notebooks, without the application and without Qt. On macOS the command above already includes the library; with Conda, on every system:

```bash
conda create -n halo -c conda-forge python=3.12 numpy scipy spiceypy h5py requests requests-cache meson meson-python ninja pkg-config gfortran pip git
conda activate halo
pip install --no-build-isolation git+https://github.com/gianlumolinari/Halo.git
halo kernels fetch        # the DE440 ephemeris, 32 MB
```

The ephemeris goes to the folder that `halo kernels status` prints; the environment variable `HALO_KERNELS` names another one, which several environments can share.

---

The optimiser of `lowthrust.MGALowThrust.solve` also needs [IPOPT](https://coin-or.github.io/Ipopt/) with `cyipopt`, which `conda install -c conda-forge cyipopt` provides. The application does not use it.

---

## Troubleshooting (Linux / macOS / Windows)

- **macOS: "Apple's compiler does not start":**
  An installed Xcode waits for its licence to be accepted: `sudo xcodebuild -license accept`. After an update of macOS, `xcode-select --install` installs missing Command Line Tools again.
- **macOS: the application does not open:**
  Read the end of `~/Library/Logs/halo.log`, or start Halo in Terminal with `~/Halo/env/bin/halo-gui`. The first start takes some seconds longer than the next ones.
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
