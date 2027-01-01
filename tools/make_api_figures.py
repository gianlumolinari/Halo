"""The figures of the guide, docs/api/figures: computed with the library, drawn with pgfplots.

    python tools/make_api_figures.py [--draw]        --draw: only draw again from the stored data

Needs the library, xelatex and pdftocairo (poppler). Every figure has its data (.dat), its source (.tex), a PDF for
halo-library-guide.pdf and an SVG for GitHub."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "docs" / "api" / "figures"
FIRST, MONTH, N = "2028-03-01", 29.530589, 30            # first initial epoch [UTC], synodic month [d], epochs per month


def sweep():
    """An L2 halo orbit over three revolutions in the ephemeris model, for initial epochs in two synodic months."""
    from halo import cislunar, spice, workflows
    from halo.ephemeris_system import time_unit
    revs, o = 3, cislunar.get_catalog_orbit("L2 Halo S (medium)")
    m, et0, orbit = o.model, spice.utc2et(FIRST), o.states(20001).x[:, :3]
    mjd0 = float(spice.et_to_mjd2000(et0))
    rows, paths = [], []
    for k in range(2 * N):
        day = MONTH * k / N
        r = workflows.cycler_ephemeris_job(m, o.x0, o.period, "earth-moon", revs=revs, patches_per_rev=8, epoch_mjd=mjd0 + day, dates=1,
                                           progress=lambda *_: None)
        turn = (r["t"] - r["t"][0]) * 86400.0 / time_unit(m) / o.period
        d = workflows._distance_from(orbit, r["synodic"]) * m.lstar / 1e3
        rows.append((day, np.linalg.norm(spice.state("MOON", et0 + day * 86400.0, "EARTH", "J2000")[:3]) / 1e3, d.max(),
                     d[(turn >= 0.5) & (turn <= revs - 0.5)].max()))
        paths.append(r["synodic"])
    rows = np.array(rows)
    np.savetxt(OUT / "epoch_sweep.dat", rows, fmt="%.5f", header="day distance whole inner", comments="")
    for name, k in (("nearest", np.argmin(rows[:N, 2])), ("farthest", np.argmax(rows[:N, 2]))):
        np.savetxt(OUT / f"path_{name}.dat", paths[k], fmt="%.6f", header="x y z", comments="")
        print(f"{name}: start {rows[k, 0]:.2f} d after {FIRST}, at most {rows[k, 2]:.2f} thousand km from the orbit of the CR3BP")
    np.savetxt(OUT / "path_cr3bp.dat", orbit[::80], fmt="%.6f", header="x y z", comments="")


def draw():
    for tex in sorted(OUT.glob("*.tex")):
        with tempfile.TemporaryDirectory() as tmp:
            for f in [tex, *OUT.glob("*.dat")]:
                shutil.copy(f, tmp)
            p = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tmp, capture_output=True, text=True)
            if p.returncode:
                raise SystemExit(p.stdout[-3000:])
            pdf = Path(tmp) / f"{tex.stem}.pdf"
            subprocess.run(["pdftocairo", "-svg", str(pdf), str(OUT / f"{tex.stem}.svg")], check=True)
            shutil.copy(pdf, OUT / pdf.name)
        print(tex.stem)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if "--draw" not in sys.argv:
        sweep()
    draw()
