"""Moon flybys of the JUICE reference tour (CReMA 5.2) read from ESA's SPICE
kernels, with the patched-conic quantities of each one.

Needs two more kernels:

    halo kernels fetch tours/juice_crema_5_2_v01.bsp tours/noe-5-2023_20200101_20500101.bsp

Prints one line per flyby and the difference between the planet-centred period
predicted by the patched model and the one in the kernel a day after closest approach.
"""
import numpy as np

from halo import spice, tours

KERNELS = [spice.kernel_path(k) for k in ("naif0012.tls", "tours/noe-5-2023_20200101_20500101.bsp", "tours/juice_crema_5_2_v01.bsp")]


def main(t0="2031-07-01", t1="2034-12-01"):
    if not all(k.is_file() for k in KERNELS):
        raise SystemExit("First run: halo kernels fetch tours/juice_crema_5_2_v01.bsp tours/noe-5-2023_20200101_20500101.bsp")
    fl = tours.classify_legs(tours.flybys_from_spk(KERNELS, -28, "JUPITER", t0, t1, alt_max=60000.0))
    print(f"{'UTC':20s} {'moon':9s} {'alt km':>8s} {'vinf':>6s} {'turn':>6s} {'pump':>6s} {'crank':>7s} "
          f"{'P patched d':>11s} {'P kernel d':>10s} {'diff %':>7s}  next leg")
    for f in fl:
        d = 100.0 * (f["period_patched"] / f["period_spk"] - 1.0)
        print(f"{f['utc']:20s} {f['moon']:9s} {f['altitude']:8.0f} {f['vinf']:6.3f} {np.degrees(f['turn']):6.2f} "
              f"{np.degrees(f['pump_out']):6.1f} {np.degrees(f['crank_out']):7.1f} "
              f"{f['period_patched'] / 86400:11.3f} {f['period_spk'] / 86400:10.3f} {d:7.2f}  "
              f"{f['leg']}")
    return fl


if __name__ == "__main__":
    main()
