<div align="center">

<img src="src/halo/gui/icon.png" width="104" alt="Halo icon">

# Halo

**An interactive astrodynamics workbench and compiled Python/Fortran library for multi-body trajectory design, dynamical systems analysis, and mission exploration.**

[**Walkthrough Video (720p HD, 7.6 MB)**](https://github.com/gianlumolinari/Halo/raw/main/docs/halo_tour.mp4) · [**Overview**](#overview) · [**Capabilities**](#capabilities) · [**Verification**](#verification-and-validation) · [**Installation**](#installation) · [**Python Library**](#python-library)

<img src="docs/figures/halo_loop.webp" width="100%" alt="Overview of Halo: flown missions, periodic orbit families, Poincaré sections, and Earth–Moon transfers">

</div>

---

## Overview

**Halo** is an open-source astrodynamics environment aimed at **undergraduate students, graduate students, educators, and researchers** working in celestial mechanics, three-body dynamics, and preliminary spacecraft mission design. Conventional mission-design packages primarily address either patched-conic Keplerian transfers or high-fidelity operational targeting. Halo bridges analytical dynamical systems theory and numerical mission analysis across two-body, circular and elliptic restricted three-body (CR3BP/ER3BP), bicircular four-body (BCR4BP), and full JPL DE440 ephemeris models.

Each module pairs interactive three-dimensional visualisation with an explicit derivation of the governing equations, quantitative comparisons against published benchmarks, and standalone script generation for **Python**, **MATLAB**, and **NASA GMAT**. All core propagators, state-transition-matrix integrators, and parallel parameter searches are implemented in compiled Fortran 90/95 with OpenMP support and are exposed through a headless Python library (`halo`) alongside the cross-platform desktop application (`halo-gui`).

---

## Capabilities

### 1. Solar System Atlas and Flown-Mission Archive

Halo provides an interactive physical and orbital catalogue of the Solar System—covering planets, major moons, dwarf planets, asteroids, and comets—together with a reconstructed archive of **46 flown and planned spacecraft missions** driven directly by official NAIF, JPL Horizons, and ESA SPICE ephemerides. Planetary globes use NASA/JPL global mosaics (including Earth cloud layers and backlit Saturn rings), small bodies render spacecraft-derived three-dimensional shape models (such as 101955 Bennu from NASA OSIRIS-REx, 67P/Churyumov–Gerasimenko from ESA Rosetta, 162173 Ryugu, and 4 Vesta), and the mission archive pairs reconstructed trajectories with **43 detailed three-dimensional spacecraft models** from NASA 3D Resources and ESA. External trajectories (CCSDS OEM, GMAT reports, or CSV) can also be imported to transform reference frames, identify impulsive manoeuvres, and quantify propagation residuals against Halo's dynamical models.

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

Halo implements core dynamical systems methods across **14 three-body systems** (Earth–Moon, Sun–Earth, Sun–Jupiter, Saturn–Titan, and other planet–moon pairs). Its capabilities include single- and multiple-shooting differential correction, pseudo-arclength continuation of periodic orbit families (Lyapunov, halo, vertical, axial, distant retrograde, resonant, and 20 additional Earth–Moon families), Floquet stability and bifurcation analysis, and quasi-periodic invariant tori computed via both the GMOS (Gómez–Mondelo–Olikara–Scheeres) and PDE (Baresi–Olikara–Scheeres) formulations. Users can construct global Poincaré surfaces of section to separate ordered and chaotic transport, compute stable and unstable invariant manifolds, search for ballistic and impulsive homoclinic and heteroclinic connections, design resonant $(p:q)$ and $(k_1, k_2)$ ballistic cyclers with multiple-shooting transition into the JPL DE440 ephemeris, and evaluate Monte Carlo station-keeping budgets under navigation and manoeuvre-execution errors.

<p align="center">
  <img src="docs/figures/page_orbits.jpg" width="49%" alt="Earth–Moon L2 southern halo periodic orbit family in the rotating frame">
  <img src="docs/figures/page_connections.jpg" width="49%" alt="Ballistic heteroclinic connection between unstable and stable manifolds of Earth–Moon L1 and L2 Lyapunov orbits">
</p>
<p align="center">
  <img src="docs/figures/page_poincare.jpg" width="49%" alt="Earth–Moon Poincaré surface of section at C = 3.15 showing 3:1 resonant islands and invariant manifolds">
  <img src="docs/figures/page_cyclers.jpg" width="49%" alt="Earth–Moon (2,1) ballistic cycler transitioned from the CR3BP into the JPL DE440 ephemeris via multiple shooting">
</p>

### 3. Interplanetary Transfers, Planetary Flybys, and Moon Tours

For heliocentric and planetocentric mission architecture, Halo supports Lambert boundary-value transfers, launch-window porkchop searches, multi-gravity-assist (MGA) flyby sequence searches, minimum-$\Delta v$ trajectory refinement, and interactive B-plane targeting. In outer-planet systems, the moon-tour module implements Tisserand graphs, resonance hopping, $v_\infty$-leveraging, and endgame transfers alongside selectable encounter datasets from JUICE (CReMA 5.2), Galileo, Cassini, and Europa Clipper. Lunar transfer modules compute low-Earth-orbit trajectories to libration-point orbits and the Gateway 9:2 near-rectilinear halo orbit (direct, manifold-assisted, and powered-flyby routes), while launch-vehicle performance models map departure energy ($C_3$) to delivered payload mass across **15 operational launch vehicles**.

<p align="center">
  <img src="docs/figures/page_interplanetary.jpg" width="49%" alt="Earth–Mars patched-conic launch window search and heliocentric transfer geometry">
  <img src="docs/figures/page_moontours.jpg" width="49%" alt="Jovian Tisserand graph and Europa resonance-hopping moon tour">
</p>
<p align="center">
  <img src="docs/figures/research_encounters.jpg" width="49%" alt="JUICE CReMA 5.2 reference tour with B-plane geometry and osculating period diagnostics">
  <img src="docs/figures/page_reach.jpg" width="49%" alt="Transfer from low Earth orbit to the Gateway 9:2 near-rectilinear halo orbit in rotating and inertial frames">
</p>

### 4. Numerical Methods, Reference Frames, and Reproducible Literature

To support coursework and method verification, Halo includes dedicated interactive laboratories covering ephemeris-based synodic/inertial reference-frame transformations (J2000 and ECLIPJ2000 to time-varying Earth–Moon, Sun–Earth, Sun–Mars, and Sun–Jupiter synodic frames), step-by-step Newton–Raphson differential correction and continuation, monodromy-matrix manifold construction, impulsive manoeuvre optimisation, dynamical model-fidelity comparisons (two-body through full DE440 with spherical harmonics and solar radiation pressure), and **nine numerical integrators** (Euler, RK4, DOP853, and symplectic schemes up to Wisdom–Holman). Five benchmark papers are built directly into the application with their governing equations and live quantitative comparisons: Koon, Lo, Marsden & Ross (2000), Ross & Roberts-Tsoukkas (2025), Campagnola & Russell (2010), Zimovan-Spreen, Howell & Davis (2020), and Broucke (1968). Full page descriptions are documented in [docs/pages.md](docs/pages.md).

<p align="center">
  <img src="docs/figures/page_correction.jpg" width="49%" alt="Step-by-step Newton–Raphson differential correction of an L2 halo orbit with STM derivation and convergence trace">
  <img src="docs/figures/page_papers.jpg" width="49%" alt="Built-in literature reproduction of Campagnola and Russell (2010) with equations and live benchmark comparison">
</p>
<p align="center">
  <img src="docs/figures/page_frames.jpg" width="49%" alt="Ephemeris-based transformation between Earth–Moon and Sun–Earth synodic frames with symbolic and numerical steps">
  <img src="docs/figures/page_station.jpg" width="49%" alt="Monte Carlo station-keeping cost analysis for an Earth–Moon L2 halo orbit with navigation and burn errors">
</p>

---

## Verification and Validation

Halo's numerical routines are tested against **185 published benchmark values** spanning astrodynamics textbooks, peer-reviewed papers, the JPL Three-Body Periodic Orbit Catalog, **NASA GMAT R2026a**, **ESA GODOT 1.20.1**, and **REBOUND 5.2.5** (leapfrog, WHFast, IAS15). The complete set of comparisons is documented in [docs/validation.md](docs/validation.md) and can be recomputed locally via `halo validate`. Of the 185 benchmarks, **182 agree within the stated tolerances**; three station-keeping cost estimates from a single thesis differ by 9–28% for reasons noted transparently in `docs/validation.md`. Selected comparisons:

| Benchmark quantity | Reference source | Published | Halo |
| --- | --- | ---: | ---: |
| Sun–Jupiter heteroclinic connection: $y$ on section $x = 1-\mu$ | Koon, Lo, Marsden & Ross (2000), Fig. 3.13(b) | `0.0422` | `0.0422` |
| Ganymede to Europa minimum-$\Delta v$ transfer [km/s] | Campagnola & Russell (2010), Table 1 | `1.71` | `1.71` |
| Earth–Moon 9:2 NRHO perilune radius [km] | Zimovan-Spreen, Howell & Davis (2020) | `3,150` | `3,153` |
| Earth–Moon $L_1$ planar orbit no. 17: half period [TU] | Broucke (1968), Table 1 | `2.3039445` | `2.3039446` |
| Earth–Moon $L_2$ halo station-keeping (2nd crossing) [m/s/yr] | Parker & Anderson (2013), Table 6-5 | `3.11` | `3.09` |
| 64-day Earth–Moon $(3,1)$ cycler in DE421: final distance [km] | NASA GMAT R2026a | `394,260.4604` | `394,260.4603` |
| 200-day heliocentric Earth–Mars arc in DE440: final distance [km] | ESA GODOT 1.20.1 | `223,980,854.9299` | `223,980,854.9299` |
| Comet 39P/Oterma (1950–1970) past Jupiter: final distance [au] | REBOUND 5.2.5 (IAS15) | `8.1854424` | `8.1854439` |

*Scope note:* Halo is intended for research, instruction, and preliminary mission analysis; it is not operational flight software.

---

## Installation

### macOS (Apple silicon)

Download the pre-packaged `Halo-…-macOS-arm64.dmg` installer from the [latest release](https://github.com/gianlumolinari/Halo/releases/latest), drag **Halo** into `Applications`, and launch it. Because the bundle is not code-signed, macOS may prompt on first launch; allow it under **System Settings → Privacy & Security → Open Anyway** (or run `xattr -dr com.apple.quarantine /Applications/Halo.app`).

### Windows 10 and 11

Open PowerShell and run the [Windows source installer](install_windows.ps1), which creates an isolated Conda environment, compiles the Fortran kernels, fetches the DE440 SPICE kernels, and adds a desktop shortcut:

```powershell
irm https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_windows.ps1 | iex
```

### macOS and Linux (build from source)

Recommended for Intel Macs, Linux workstations, or tracking the latest `main` branch. With Git and Conda installed:

```bash
git clone https://github.com/gianlumolinari/Halo.git
cd Halo
bash install_macos.sh --make-app     # Linux: bash install_linux.sh
```

Keep the cloned directory in place after installation (the app uses an editable install linked to the compiled Fortran module). See [docs/INSTALL_GUIDE.md](docs/INSTALL_GUIDE.md) for platform-specific troubleshooting.

---

## Python Library

Everything outside `halo.gui` operates headlessly without Qt or a display, exposing the compiled Fortran propagators and dynamical systems solvers directly to Python scripts and Jupyter notebooks:

```bash
conda create -n halo -c conda-forge python=3.12 numpy scipy spiceypy h5py requests requests-cache meson meson-python ninja pkg-config gfortran pip git
conda activate halo
pip install --no-build-isolation git+https://github.com/gianlumolinari/Halo.git
halo kernels fetch        # JPL DE440s ephemeris and leap-second/PCK kernels (~32 MB)
halo validate             # recompute the 185 published benchmark quantities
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

Full API documentation and standalone scripts are provided in [docs/library-guide.md](docs/library-guide.md), [examples/](examples), and [notebooks/](notebooks).

---

## Citation and Licence

- **Citing Halo:** Use GitHub's *Cite this repository* button or [`CITATION.cff`](CITATION.cff).
- **Licence:** Source code is released under the [BSD 3-Clause Licence](LICENSE).
- **Data & Asset Attribution:** Planetary ephemerides and mission trajectories originate from NAIF, JPL Horizons, and the ESA SPICE Service. Planetary textures, small-body shape models, and 3D spacecraft meshes retain their original source licences, documented in [textures](src/halo/data/textures/ATTRIBUTION.md), [shapes](src/halo/data/shapes/ATTRIBUTION.md), and [models](src/halo/data/models/ATTRIBUTION.md).
- **Issues & Feedback:** Please report bugs or scientific discrepancies on the [issue tracker](https://github.com/gianlumolinari/Halo/issues).
