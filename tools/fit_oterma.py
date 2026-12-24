"""Fit one trajectory of the circular Sun-Jupiter problem to the real path of comet 39P/Oterma and write src/halo/data/oterma.json.

The unknowns are the six numbers of the state at the middle of the inner orbit. The two passages by Jupiter make the
path very sensitive to them, so the fit starts with the years between the passages and then takes in more on both sides.
Started in 1947, 1950, 1952, 1954 or 1957 it ends on the same trajectory.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from halo import oterma as O
from halo import spice

EPOCH = 1954.0
STAGES = ((1938.5, 1962.5, "soft_l1"), (1934.0, 1966.0, "soft_l1"), (1926.0, 1972.0, "soft_l1"), (1915.0, 1984.0, "soft_l1"), (1915.0, 1984.0, "linear"))

if __name__ == "__main__":
    spice.load_default()
    x = O.real(EPOCH)[0]
    for a, b, loss in STAGES:
        y = np.arange(a, b, 0.25)
        goal = O.real(y)[:, :3]
        q = least_squares(lambda s: (O.three_body(y, s, EPOCH)[:, :3] - goal).ravel(), x, x_scale=0.01, loss=loss, f_scale=0.05, max_nfev=60)
        x = q.x
        gap = np.linalg.norm(O.three_body(y, x, EPOCH)[:, :3] - goal, axis=1)
        print(f"{a:.0f} to {b:.0f}: rms {np.sqrt(np.mean(gap**2)):.4f}, largest {gap.max():.4f} of the Sun-Jupiter distance; C = {float(O.model().jacobi(x)):.5f}", flush=True)
    out = Path(O.__file__).parent / "data" / "oterma.json"
    out.write_text(json.dumps(dict(epoch=EPOCH, x0=[float(v) for v in x], jacobi=float(O.model().jacobi(x)), stages=STAGES,
                                   source="JPL Horizons, 39P; fit by tools/fit_oterma.py"), indent=1) + "\n", encoding="utf-8")
    O.fit.cache_clear()
    print(json.dumps(O.summary(), indent=1))
