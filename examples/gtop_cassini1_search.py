"""GTOP Cassini1 global search without the known answer (halo.gtop.edge_search).

    python examples/gtop_cassini1_search.py [--seeds N]

jDE on the plain variables and on each leg's 360-degree-edge parameterisation
(the leg's time of flight measured from the time at which its prograde transfer
angle wraps, log10 of the distance searched), N seeds each; prints every run and
the best point against the published 4.9307 km/s. About 2 minutes on 8 cores.
"""
import argparse
import time

import numpy as np

from halo import gtop

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    t = time.time()
    r = gtop.edge_search(seeds=tuple(range(a.seeds)))
    d = gtop.cassini1().details(r["x"])
    print(f"best {r['f']:.6f} km/s ({'plain' if r['leg'] is None else f'edge of leg {r[chr(108)+chr(101)+chr(103)]}'}), "
          f"GTOP 4.9307; x = {np.round(r['x'], 4).tolist()}; first Venus swing-by rp {d['rp'][0]:.1f} km; "
          f"{time.time() - t:.0f} s")
