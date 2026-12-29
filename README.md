<div align="center">

<img src="src/halo/gui/icon.png" width="96" alt="">

# Halo

Spacecraft trajectory design and three-body dynamics for macOS, Windows and Linux.

[**Watch the video**](https://github.com/gianlumolinari/Halo/blob/main/docs/halo_tour.mp4) · [**Installation**](#installation) · [**Features**](#features)

<img src="docs/figures/halo_loop.webp" width="100%" alt="Halo in action, from Cassini’s flight to Saturn to families of periodic orbits and Earth–Moon transfers">

</div>

## Installation

**macOS · Apple silicon**

Download the macOS arm64 disk image from the [latest release](https://github.com/gianlumolinari/Halo/releases/latest). Open the DMG, drag Halo into Applications and launch it. The app is unsigned. If macOS blocks the first launch, review the prompt in **System Settings → Privacy & Security**.

**Windows 10 and 11**

Open PowerShell and run the [Windows installer](install_windows.ps1).

```powershell
irm https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_windows.ps1 | iex
```

The installer downloads the source, sets up the build environment and creates a Halo shortcut on your desktop. Open that shortcut after installation finishes.

**macOS and Linux · Build from source**

Use this route for Intel Macs, Linux or the latest features on the main branch. With Git and Conda installed, open a terminal and download the repository.

```bash
git clone https://github.com/gianlumolinari/Halo.git
cd Halo
```

On macOS, run the following command, then open Halo in your user Applications folder.

```bash
bash install_macos.sh --make-app
```

On Linux, run the following command, then launch Halo from the applications menu.

```bash
bash install_linux.sh
```

Keep the source folder in place after installation. The scripts compile the Fortran routines and download the SPICE ephemeris files. See the [installation guide](docs/INSTALL_GUIDE.md) for troubleshooting.

## Features

### Mission design

<img src="docs/figures/page_missions.jpg" width="49%" alt="Cassini trajectory and detailed spacecraft model"> <img src="docs/figures/page_interplanetary.jpg" width="49%" alt="Earth to Mars launch windows and transfer geometry">

- Explore Solar System bodies and spacecraft missions with interactive 3D models and time controls.
- Search launch windows, solve Lambert transfers and compare gravity-assist sequences.
- Compare launch vehicle performance, payload capacity and departure energy.
- Import trajectory files and inspect manoeuvres, reference frames and propagation differences.

### Periodic orbits and connections

<img src="docs/figures/research_orbits.jpg" width="49%" alt="Earth–Moon halo family coloured by Jacobi constant"> <img src="docs/figures/page_connections.jpg" width="49%" alt="Stable and unstable manifolds connecting two periodic orbits">

- Continue periodic orbit families and colour them by Jacobi constant, period, stability or altitude.
- Select individual orbits on characteristic curves and inspect their Floquet multipliers and bifurcations.
- Match two families at a common Jacobi constant and search for transfers along their invariant manifolds.

<img src="docs/figures/page_poincare.jpg" width="49%" alt="Resonances and invariant manifolds on an Earth–Moon Poincaré section"> <img src="docs/figures/page_reach.jpg" width="49%" alt="Transfer from low Earth orbit to a near-rectilinear halo orbit">

- Select a Poincaré section crossing to trace its orbit in rotating and inertial frames.
- Explore cyclers, quasi-periodic orbits and station-keeping strategies.
- Compare transfers from parking orbits and refine trajectories in an ephemeris model.

### Moon tours and flybys

<img src="docs/figures/page_moontours.jpg" width="49%" alt="Resonance hopping on a Tisserand graph"> <img src="docs/figures/research_encounters.jpg" width="49%" alt="JUICE reference tour with selectable encounters and osculating periods">

- Explore encounters from JUICE, Galileo, Cassini and Europa Clipper on a Tisserand graph.
- Inspect B-plane geometry, pump and crank angles, and feasible resonant returns.
- Compare patched-conic and ephemeris periods at different times after closest approach.

### Numerical methods and export

<img src="docs/figures/page_correction.jpg" width="49%" alt="Differential correction of a halo orbit"> <img src="docs/figures/page_frames.jpg" width="49%" alt="Transformation between rotating reference frames">

- Follow differential correction, reference-frame transformations and manifold construction step by step.
- Compare numerical integrators and dynamical models on the same trajectory.
- Export figures, orbit states and scripts for Python, MATLAB and GMAT. Use the Halo library for parameter studies.
