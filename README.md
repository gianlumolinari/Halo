<div align="center">

<img src="src/halo/gui/icon.png" width="104" alt="Halo icon">

# Halo

**An interactive astrodynamics workbench and compiled Python/Fortran library for multi-body trajectory design, dynamical systems analysis, and mission exploration.**

[**Walkthrough Video**](https://github.com/gianlumolinari/Halo/raw/main/docs/halo_tour.mp4) · [**Overview**](#overview) · [**Capabilities**](#capabilities) · [**Verification**](#verification-and-validation) · [**Installation**](#installation) · [**Python Library**](#python-library) · [**Browser Version**](https://gianlumolinari.github.io/Halo-web/)

<img src="docs/figures/halo_loop.webp" width="100%" alt="Overview of Halo: flown missions, periodic orbit families, Poincaré sections, and Earth–Moon transfers">

</div>

---

## Overview

**Halo** helps students and researchers explore spacecraft trajectories. Start with a periodic orbit, follow a manifold to a Poincaré section and compare the resulting transfer with a trajectory propagated using JPL ephemerides. Models include two-body motion, the circular and elliptic restricted three-body problems, Hill's problem, the bicircular problem, a restricted four-body problem with elliptic and inclined orbits, and an N-body model with positions from the JPL ephemeris DE440.

The desktop application combines interactive plots, equations and worked examples. On supported pages, copy Python or MATLAB code to reproduce a calculation or export a GMAT script. The Python library calls compiled Fortran routines for propagation and variational equations. Some searches use OpenMP when available.

The pages of the application can also be used without an installation in the [browser version](https://gianlumolinari.github.io/Halo-web/). The first start takes longer, because the program is downloaded.

---

## Capabilities

### 1. Solar System Atlas and Flown-Mission Archive

Explore planets, moons and small bodies, then inspect flown and planned missions using SPICE trajectories and JPL Horizons data. The atlas includes textured globes and shape models. Selected missions include detailed spacecraft meshes. Import external trajectories to compare frames, identify impulsive manoeuvres and measure propagation residuals.

<p align="center">
  <img src="docs/figures/page_atlas.jpg" width="49%" alt="Solar System atlas: Saturn with NASA/JPL Cassini global mosaic and backlit ring texture">
  <img src="docs/figures/atlas_earth.jpg" width="49%" alt="Solar System atlas: Earth with NASA Blue Marble texture, clouds, and physical parameters">
</p>
<p align="center">
  <img src="docs/figures/atlas_bennu.jpg" width="49%" alt="Solar System atlas: 101955 Bennu rendered from the NASA OSIRIS-REx laser altimeter 3D shape model">
  <img src="docs/figures/missions_jwst.jpg" width="49%" alt="Missions archive: James Webb Space Telescope Sun–Earth L2 halo trajectory and NASA 3D spacecraft model">
</p>
<p align="center">
  <img src="docs/figures/page_missions.jpg" width="49%" alt="Missions archive: Cassini–Huygens Venus–Earth–Jupiter flyby cruise to Saturn and NASA 3D model">
  <img src="docs/figures/missions_clipper.jpg" width="49%" alt="Missions archive: Europa Clipper Mars–Earth gravity-assist trajectory to Jupiter and NASA 3D model">
</p>

### 2. Multi-Body Dynamics, Periodic Orbits, and Invariant Manifolds

Compute families of periodic orbits using differential correction and continuation: planar Lyapunov, halo, vertical and axial orbits, butterfly orbits and other branches of the halo family, short- and long-period orbits of the triangular points, distant retrograde and prograde orbits, and resonant orbits. Explore stability, bifurcations, quasi-periodic orbits on invariant tori, Poincaré sections, homoclinic and heteroclinic connections. Trace cyclers in the rotating frame and carry several revolutions into the DE440 ephemeris model by multiple shooting, with a homotopy in the masses of the perturbing bodies and a sweep of the initial epoch ([method](docs/api/03-periodic-orbits.md#39-transition-from-the-cr3bp-to-the-ephemeris-model)). Use Monte Carlo simulations to estimate station-keeping costs.

<p align="center">
  <img src="docs/figures/page_orbits.jpg" width="49%" alt="Earth–Moon L2 southern halo periodic orbit family in the rotating frame">
  <img src="docs/figures/page_connections.jpg" width="49%" alt="Ballistic heteroclinic connection between unstable and stable manifolds of Earth–Moon L1 and L2 Lyapunov orbits">
</p>
<p align="center">
  <img src="docs/figures/page_poincare.jpg" width="49%" alt="Earth–Moon Poincaré surface of section at C = 3.15 showing 3:1 resonant islands and invariant manifolds">
  <img src="docs/figures/page_cyclers.jpg" width="49%" alt="Earth–Moon (2,1) ballistic cycler transitioned from the CR3BP into the JPL DE440 ephemeris via multiple shooting">
</p>

### 3. Interplanetary Transfers, Planetary Flybys, and Moon Tours

Compare Lambert transfers, launch windows and gravity-assist sequences. Study Tisserand graphs, resonance hopping and endgame transfers for moon tours, including encounters from JUICE, Galileo, Cassini and Europa Clipper. Explore routes to lunar libration-point orbits and compare launch energy with vehicle performance curves.

<p align="center">
  <img src="docs/figures/page_interplanetary.jpg" width="49%" alt="Earth–Mars patched-conic launch window search and heliocentric transfer geometry">
  <img src="docs/figures/page_moontours.jpg" width="49%" alt="Jovian Tisserand graph and Europa resonance-hopping moon tour">
</p>
<p align="center">
  <img src="docs/figures/research_encounters.jpg" width="49%" alt="JUICE CReMA 5.2 reference tour with B-plane geometry and osculating period diagnostics">
  <img src="docs/figures/page_reach.jpg" width="49%" alt="Transfer from low Earth orbit to the Gateway 9:2 near-rectilinear halo orbit in rotating and inertial frames">
</p>

### 4. Numerical Methods, Reference Frames, and Reproducible Literature

Work through frame changes, differential correction, manifold construction, optimisation and integration methods. **Reproduce a paper** includes five worked examples. Four compare selected numerical results with reference data. For Ross and Roberts-Tsoukkas (AAS 25-621), Halo propagates three representative Earth–Moon cyclers from stored initial states to illustrate Figure 1. See the [page guide](docs/pages.md).

<p align="center">
  <img src="docs/figures/page_correction.jpg" width="49%" alt="Step-by-step Newton–Raphson differential correction of an L2 halo orbit with STM derivation and convergence trace">
  <img src="docs/figures/page_papers.jpg" width="49%" alt="Built-in literature reproduction of Campagnola and Russell (2010) with equations and live benchmark comparison">
</p>
<p align="center">
  <img src="docs/figures/page_frames.jpg" width="49%" alt="Ephemeris-based transformation between Earth–Moon and Sun–Earth synodic frames with symbolic and numerical steps">
  <img src="docs/figures/page_station.jpg" width="49%" alt="Monte Carlo station-keeping cost analysis for an Earth–Moon L2 halo orbit with navigation and manoeuvre execution errors">
</p>

---

## Verification and Validation

Run `halo validate` to repeat the [comparisons](docs/validation.md) with published tables, JPL catalogue entries and calculations with GMAT, GODOT and REBOUND. For the three-body problem they include equilibrium points, halo families and their bifurcations, resonant, horseshoe and retrograde co-orbital orbits, and Hill's problem. Each value is listed with its source and tolerance. Station-keeping costs are estimates.

| Benchmark quantity | Reference source | Published | Halo |
| --- | --- | ---: | ---: |
| Sun–Jupiter heteroclinic connection: $y$ on section $x = 1-\mu$ | Koon, Lo, Marsden & Ross (2000), Fig. 22(b), read from plot | ≈ 0.0422 | `0.0422` |
| Ganymede to Europa minimum-Δv transfer [km/s] | Campagnola & Russell (2010), Table 1 | `1.71` | `1.71` |
| Earth–Moon 9:2 NRHO perilune radius [km], assumed unit scales | Zimovan-Spreen, Howell & Davis (2020) | ≈ 3,150 | `3,153` |
| Earth–Moon $L_1$ planar orbit no. 17: half period [TU] | Broucke (1968), Table 1 | `2.3039445` | `2.3039446` |
| Earth–Moon $L_2$ halo orbit no. 8: half period [TU] | Gómez et al. (2001), Table 2.16 | `1.38129806` | `1.38129806` |
| 64-day Earth–Moon $(3,1)$ cycler in DE421: final distance [km] | NASA GMAT R2026a | `394,260.4604` | `394,260.4603` |
| 200-day heliocentric Earth–Mars arc in DE440: final distance [km] | ESA GODOT 1.20.1 | `223,980,854.9299` | `223,980,854.9299` |
| Comet 39P/Oterma (1950–1970) past Jupiter: final distance [au] | REBOUND 5.2.5 (IAS15) | `8.1854424` | `8.1854439` |

*Scope note:* Halo is intended for research, instruction, and preliminary mission analysis; it is not operational flight software.

---

## Installation

### Windows 10 and 11

Open PowerShell and run the [Windows source installer](install_windows.ps1), which creates an isolated Conda environment, compiles the Fortran kernels, fetches the DE440 SPICE kernels, and adds a desktop shortcut:

```powershell
irm https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_windows.ps1 | iex
```

### macOS 12 or later (Apple silicon and Intel)

Open Terminal and run the [macOS source installer](install_macos.sh). It needs neither Conda nor Homebrew:

```bash
curl -fsSL https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_macos.sh | bash
```

It puts Halo with a Python 3.12 of its own and a Fortran compiler into `~/Halo`, compiles the Fortran kernels, fetches the DE440 SPICE kernels, and creates **Halo** in the Applications folder of your home folder. If Apple's Command Line Tools are missing, macOS asks to install them first. Run the same command again to update.

### Linux

Install Git, clone the repository, run the installer and open **Halo** from the applications menu. Keep the cloned directory in place after the installation.

```bash
git clone https://github.com/gianlumolinari/Halo.git
cd Halo
bash install_linux.sh
```

See [docs/INSTALL_GUIDE.md](docs/INSTALL_GUIDE.md) for what the installers do, for installing from a copy of the repository, and for troubleshooting.

---

## Python Library

Use the core library without a display from Python or a Jupyter notebook. The macOS installer has set it up already: its Python is `~/Halo/env/bin/python`. With Conda, on every system:

```bash
conda create -n halo -c conda-forge python=3.12 numpy scipy spiceypy h5py requests requests-cache meson meson-python ninja pkg-config gfortran pip git
conda activate halo
pip install --no-build-isolation git+https://github.com/gianlumolinari/Halo.git
halo kernels fetch        # JPL DE440s ephemeris and leap-second/PCK kernels (~32 MB)
halo validate             # recompute the published benchmark quantities
```

Example—searching for ballistic heteroclinic connections between Earth–Moon $L_1$ and $L_2$ Lyapunov orbits:

```python
from halo import manifold_links

out = manifold_links.search("earth-moon", "L1 Lyapunov", "L2 Lyapunov", size=0.15, n=120)
m = out["po_a"].model
for c in out["res"]["connections"]:
    print(f"{c.tof * m.tstar / 86400:.2f} days, Δv = {c.dv * 1000:.4f} m/s")
```

```text
34.98 days, Δv = 0.0000 m/s
35.01 days, Δv = 0.0000 m/s
```

Short examples are in [docs/library-guide.md](docs/library-guide.md), [examples/](examples) and [notebooks/](notebooks). The [guide to the library](docs/api/README.md) explains the equations of motion, theorems, derivations and numerical methods behind the functions in eleven chapters with their sources, and the [reference](docs/api/reference.md) lists all functions.

---

## Citation and Licence

- **Citing Halo:** Use GitHub's *Cite this repository* button or [`CITATION.cff`](CITATION.cff).
- **Use of AI tools:** AI tools were used in the development of Halo, especially for the graphical interface, and also for the documentation and the installers. The application is based on the author's own research scripts and validation cases. The equations of motion and the main theory were checked by hand by the author.
- **Licence:** Source code is released under the [BSD 3-Clause Licence](LICENSE).
- **Data & Asset Attribution:** Planetary ephemerides and mission trajectories originate from NAIF, JPL Horizons, and the ESA SPICE Service. Planetary textures, small-body shape models, and 3D spacecraft meshes retain their original source licences, documented in [textures](src/halo/data/textures/ATTRIBUTION.md), [shapes](src/halo/data/shapes/ATTRIBUTION.md), and [models](src/halo/data/models/ATTRIBUTION.md).
- **Issues & Feedback:** Please report bugs or scientific discrepancies on the [issue tracker](https://github.com/gianlumolinari/Halo/issues).
