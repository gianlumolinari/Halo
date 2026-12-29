<div align="center">

<img src="src/halo/gui/icon.png" width="120" alt="">

# Halo

Spacecraft trajectory design and three-body dynamics.<br>A desktop application and a Python library, for macOS, Windows and Linux.

[**The application**](#the-application) · [**The Python library**](#the-python-library) · [Halo or GMAT?](#when-to-use-halo-and-when-gmat) · [Checks](#checked-against-published-numbers) · [Video (10 MB)](https://github.com/gianlumolinari/Halo/raw/main/docs/halo_tour.mp4)

<img src="docs/figures/halo_loop.webp" width="100%" alt="Cassini on its way to Saturn, a family of halo orbits, the manifolds of one of them, a connection from L1 to L2, and an Earth-Moon cycler">

</div>

Halo is for the first part of a mission: finding the trajectory. It goes from a body of the Solar System to a transfer or a tour, and to the rockets that can launch it. It also covers the three-body problem: periodic orbits, their manifolds, the connections between them, and cyclers, in 14 systems.

It comes in two parts, which can be used separately:

| | What it is | For |
| --- | --- | --- |
| **[The application](#the-application)** | A window with 19 pages. No programming, no Python to install | Designing a mission, comparing options, courses |
| **[The Python library](#the-python-library)** | `import halo`: the same computations in scripts and notebooks, without any window | Parameter studies, research, your own code |

- **Every result can be taken along.** As a Python script, a MATLAB script or a script for NASA's GMAT, each to be run on its own.
- **The numbers can be checked.** 195 values from papers, textbooks, JPL's orbit catalogue, NASA GMAT, ESA GODOT and REBOUND are computed again and shown next to the originals.
- **The method is on the page.** Rotation matrices, differential correction and manifolds worked out with your own numbers, equations with their sources, exercises, and five papers to work through.

## Research examples on main

[**Earth–Moon cycler stability**](docs/cycler_stability.md) · [Run the numerical example](examples/cycler_stability.py) · [Mission flybys and orbit families](docs/research_views.md)

<img src="docs/figures/research_orbits.jpg" width="49%" alt="Earth–Moon L1 northern halo family by Jacobi constant"> <img src="docs/figures/research_window.jpg" width="49%" alt="Planar stability interval of a (2,1) cycler">

These additions are available [from source](#the-application-from-source) and postdate the 0.12.0 installer.

## The application

### Download

| System | How | First start |
| --- | --- | --- |
| macOS 11 or later, Apple silicon | `Halo-…-macOS-arm64.dmg` from the [releases page](https://github.com/gianlumolinari/Halo/releases/latest) | System Settings, Privacy & Security, *Open Anyway* |
| Windows 10, 11 | [One command](#the-application-from-source) in PowerShell; it installs everything, Python included | The Halo shortcut on the Desktop |
| Linux, Intel Mac | [From source](#the-application-from-source) with one script | From the applications menu or folder |

The Mac file needs no Python. It is not signed, which is why macOS asks the first time.

### From a body to a mission

<img src="docs/figures/page_missions.jpg" width="49%" alt="Trajectory and model of Cassini"> <img src="docs/figures/page_interplanetary.jpg" width="49%" alt="Transfer from the Earth to Mars">

| Page | What is in it |
| --- | --- |
| **Solar System atlas** | 93 planets, moons, asteroids and comets in 3D, and where they are on a date |
| **Missions** | 47 trajectories from JPL, NAIF and ESA ephemerides, measured and predicted parts marked, and 3D models of 39 spacecraft; ESA's own models of ten can be downloaded from ESA |
| **Your own trajectory** | A file from any program (CCSDS OEM, GMAT report, CSV) in any frame, inertial or synodic: which model it follows, where its engine fires, and how far Halo's models drift from it |
| **Orbit basics** | One orbit about one body: elements, ground track, J₂ drift, eclipses, manoeuvres |
| **Interplanetary** | Launch windows, Lambert arcs, a search for the sequence of flybys, planetary flybys with a lesson on the B-plane and the flybys of real missions, return trips, transfers to the Moon |
| **Moon tours** | Tisserand graph, resonance hopping, v∞ leveraging and endgame at the moons of the giant planets |
| **Rockets** | Payload against launch energy of the 15 rockets and variants in use, with sources; fairings, launch times from ten sites, and a one-page mission card |

### The three-body problem

<img src="docs/figures/page_orbits.jpg" width="49%" alt="Family of halo orbits about L2"> <img src="docs/figures/page_connections.jpg" width="49%" alt="Manifolds of two Lyapunov orbits and the connection between them">
<img src="docs/figures/page_poincare.jpg" width="49%" alt="Poincaré map of the Earth–Moon system with the 3:1 resonant orbits and their manifolds"> <img src="docs/figures/page_cyclers.jpg" width="49%" alt="The stable (2,1) cycler of Ross and Roberts-Tsoukkas with the real Earth, Moon and Sun">
<img src="docs/figures/page_reach.jpg" width="49%" alt="Transfer from a low Earth orbit past the Moon to the orbit planned for the Gateway"> <img src="docs/figures/page_station.jpg" width="49%" alt="Simulated cost of staying on a halo orbit for a year">

| Page | What is in it |
| --- | --- |
| **Periodic orbits** | Lyapunov, halo, vertical, axial and distant retrograde families, 20 less common families in 3D, stability and bifurcations, the quasi-periodic orbits around them by two methods, the zero-velocity surface in 3D, correction in the DE440 ephemeris, and the cost of station-keeping with navigation and burn errors |
| **Poincaré map** | All motions of one energy in one picture: islands and chaotic regions, the resonant orbits among them with their manifolds, and the path that starts at any point you click |
| **Manifolds & connections** | Manifold tubes, Poincaré sections, heteroclinic and homoclinic connections, with and without a manoeuvre |
| **Reaching an orbit** | From a parking orbit to a halo orbit or the Gateway's near-rectilinear orbit: straight, along the stable manifold, or with a burn near the Moon; cost against flight time |
| **Cyclers** | Resonant and (k₁, k₂) cyclers, with their stability, and their correction among the real bodies, with the start dates for which it works |
| **Model fidelity** | The same trajectory with two bodies, three, four, and the DE440 ephemeris |

### Learn the method

<img src="docs/figures/page_correction.jpg" width="49%" alt="Newton's method closing a halo orbit, iteration by iteration"> <img src="docs/figures/page_frames.jpg" width="49%" alt="A state converted from Earth–Moon synodic to Sun–Earth synodic coordinates">

| Page | What is in it |
| --- | --- |
| **Frames and rotations** | Direction cosine matrices as functions of the angles, turn by turn, with your angles and your vector, and the angles back from a matrix. Synodic frames on a date: a state between ECLIPJ2000 or J2000 and the Earth–Moon, Sun–Earth, Sun–Mars and Sun–Jupiter frames, in any combination, with every step in symbols and in numbers |
| **Differential correction** | Newton's method on a periodic orbit from your own guess: the residual, the Jacobian from the state transition matrix and the step at every iteration, then the continuation to the family, and multiple shooting next to a single arc |
| **Building a manifold** | From a periodic orbit to its stable or unstable manifold in seven steps, from the monodromy matrix to the Poincaré section |
| **Numerical integrators** | Nine integrators on the same orbit with the same work, symplectic ones included: energy, position, cost, and one step in numbers |
| **Optimising a manoeuvre** | When and in which direction to burn so that raising an orbit costs least, after an example of ESA: steepest descent, Newton's method and a population search, one step at a time from your own first guess |
| **Reproduce a paper** | Five papers, below |

<img src="docs/figures/page_papers.jpg" width="100%" alt="Background, equations, figure and printed values of a paper">

Each paper has its question, the background, the equations with the numbers they have in the paper, the steps, a figure, and the printed values next to Halo's:

1. Koon, Lo, Marsden and Ross (2000), heteroclinic connections between periodic orbits
2. Ross and Roberts-Tsoukkas (2025), stable Earth–Moon cyclers
3. Campagnola and Russell (2010), the endgame problem at the moons of Jupiter and Saturn
4. Zimovan-Spreen, Howell and Davis (2020), near-rectilinear halo orbits
5. Broucke (1968), periodic orbits with Earth–Moon masses

All pages are described in [docs/pages.md](docs/pages.md).

## When to use Halo, and when GMAT

NASA's [General Mission Analysis Tool](https://sourceforge.net/projects/gmat/) flies a given trajectory in detail and corrects it, and it has supported real missions. Halo does not replace it. It answers the questions that come before, and hands the answer over.

| | Halo | GMAT |
| --- | --- | --- |
| **When can we leave, and past which planets?** | Searches launch dates, flight times and sequences of flybys; porkchop plots; Δv budget | Corrects or optimises a trajectory from a first guess |
| **Which periodic orbits exist, and are they stable?** | Families, stability, bifurcations, 14 systems | Libration points as origins of axes; orbits from a first guess |
| **What leads to an orbit, and what connects two?** | Manifolds, Poincaré sections, connections, cyclers | Not described in its user guide |
| **Which rocket can launch it?** | Payload of 15 rockets and variants, launch times | Not described in its user guide |
| **Seeing how it works** | Equations, each iteration, published examples, code | Tutorials on its own use |
| **Forces in detail** | Point masses, gravity fields to a given degree, sunlight pressure with shadows | Drag, tides, relativity and attitude too |
| **Engines, tanks, finite burns** | Impulses, and low thrust in a simple form | Yes |
| **Ground stations, tracking, orbit determination** | No | Yes |
| **Flight operations** | No | Yes |

The comparison refers to GMAT R2026a and its user guide.

**From one to the other.** A trajectory from GMAT, as a report or an OEM file, opens in **Your own trajectory**. On the pages whose result is a flight, **Code → NASA GMAT** writes it as a GMAT script. The scripts of 15 different results were run in GMAT. At the end the two programs are 4 m apart at the Moon after a transfer from low Earth orbit, 32 m after one turn of an unstable halo orbit of the Moon, and at most about 5 km, after one turn of a halo orbit of the Sun and the Earth. Most of that is the ephemeris, DE424 in GMAT and DE440 in Halo: with DE424 in both, 0.3 m, 2 m and 0.7 km remain.

<img src="docs/figures/page_own.jpg" width="100%" alt="A flight past the Moon written by GMAT, opened in Halo in axes that turn with the Earth and the Moon">

**With the same ephemeris** the two agree to 0.02 mm after a day in low Earth orbit, 12 cm after a flyby of the Moon at 100 km, and 0.6 m after 64 days on an Earth–Moon cycler. The flights are in [`tools/gmat_compare`](tools/gmat_compare), and GMAT's answers are kept in the repository.

## Checked against published numbers

A few of the 195:

| Quantity | Source | Published | Halo |
| --- | --- | ---: | ---: |
| Heteroclinic connection, Sun–Jupiter: y on the section | Koon et al. 2000, Fig. 3.13(b) | 0.0422 | 0.0422 |
| Stable (1,1) Earth–Moon cycler: Jacobi constant | Ross and Roberts-Tsoukkas 2025, Table 3 | 3.151176 | 3.151176 |
| Ganymede to Europa: least Δv [km/s] | Campagnola and Russell 2010, Table 1 | 1.71 | 1.71 |
| 9:2 near-rectilinear orbit: closest distance to the Moon [km] | Zimovan-Spreen et al. 2020 | 3,150 | 3,153 |
| Orbit 17 about L1: half period | Broucke 1968, Table 1 | 2.3039445 | 2.3039446 |
| 200 days on an Earth–Mars arc: final distance [km] | ESA GODOT 1.20.1 | 223,980,854.9299 | 223,980,854.9299 |
| L2 halo orbit, 10,000 km out of the plane: station-keeping, aiming at the second crossing [m/s per year] | Parker and Anderson 2013, Table 6-5 | 3.11 | 3.09 |
| 64 days on the (3,1) Earth–Moon cycler: final distance [km] | NASA GMAT R2026a | 394,260.4604 | 394,260.4603 |

The full list, with the differences, the assumptions and the limits of the models, is in [docs/validation.md](docs/validation.md). 192 of the 195 agree within the difference stated there. Three station-keeping costs from one thesis differ by 9 to 28 %, and the reason is not known. `halo validate` computes it again.

## The Python library

The library is everything in `halo` except `halo.gui`. It needs neither Qt nor a screen, and the propagators are in Fortran.

```bash
conda create -n halo -c conda-forge python=3.12 numpy scipy spiceypy h5py requests requests-cache meson meson-python ninja pkg-config gfortran pip git
conda activate halo
pip install --no-build-isolation git+https://github.com/gianlumolinari/Halo.git
halo kernels fetch        # the DE440 ephemeris, 32 MB
halo validate             # the 195 published numbers
```

The compiler in that list builds the Fortran part. Halo is not on PyPI. To add the application to the same environment, install `"halo[gui] @ git+https://github.com/gianlumolinari/Halo.git"` instead, and start it with `halo-gui`.

```python
from halo import manifold_links

# connections between the L1 and L2 Lyapunov orbits of the Earth-Moon system
out = manifold_links.search("earth-moon", "L1 Lyapunov", "L2 Lyapunov", size=0.15, n=120)
m = out["po_a"].model
for c in out["res"]["connections"]:
    print(f"{c.tof * m.tstar / 86400:.2f} days, manoeuvre {c.dv * 1000:.4f} m/s")
```

```
34.98 days, manoeuvre 0.0000 m/s
35.01 days, manoeuvre 0.0000 m/s
```

The same page as a script: every **Code** button in the application has a version that uses the library. More in [docs/library-guide.md](docs/library-guide.md), [examples](examples) and [notebooks](notebooks). Most of the examples draw with `matplotlib`, and the low-thrust one uses `cyipopt`: `conda install -c conda-forge matplotlib cyipopt`. They write their figures in the current folder.

## The application from source

Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_windows.ps1 | iex
```

macOS and Linux:

```bash
git clone https://github.com/gianlumolinari/Halo.git
cd Halo
bash install_macos.sh --make-app     # Linux: bash install_linux.sh
```

The script creates a conda environment, compiles the Fortran code, installs the library and the application, and adds a shortcut. The first run takes 15 to 30 minutes, most of it downloads.

<details>
<summary>In a conda environment of your own</summary>

```bash
conda env create -f environment.yml
conda activate halo
pip install --no-build-isolation -e . -Cbuild-dir=build
halo-gui
```

</details>

Troubleshooting is in [docs/INSTALL_GUIDE.md](docs/INSTALL_GUIDE.md).

## About

**Background.** Halo builds on three-body research code written earlier by the author, who also checked and validated much of the underlying physics. It is not flight software.

**Citing.** Use *Cite this repository* at the top right of this page, or [`CITATION.cff`](CITATION.cff).

**Questions and errors.** Please open an [issue](https://github.com/gianlumolinari/Halo/issues), with the page and the inputs.

**Licences.** The code is under the [BSD 3-Clause licence](LICENSE). Ephemerides and mission trajectories come from NAIF, JPL Horizons and the ESA SPICE Service. Planet maps, shape models and spacecraft models keep the terms of their sources, listed in [textures](src/halo/data/textures/ATTRIBUTION.md), [shapes](src/halo/data/shapes/ATTRIBUTION.md) and [models](src/halo/data/models/ATTRIBUTION.md). Bodies without a measured shape are labelled as illustrative in the atlas.
