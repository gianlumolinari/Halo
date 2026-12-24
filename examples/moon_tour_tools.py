"""Classical moon-tour tools beyond resonance hopping: cranking, non-resonant
(pi) transfers, v_inf leveraging, capture with a moon flyby and an endgame.
The cases are illustrative, not flown tours."""
import numpy as np

from halo import tours

DAY = 86400.0
J, S = tours.MoonSystem.system("JUPITER"), tours.MoonSystem.system("SATURN")


def main():
    c = tours.crank_sequence(S["TITAN"], 5.5, 1, 1, 0.0, np.pi, alt_min=1000.0)
    print(f"Titan 1:1 cranking at 5.5 km/s: {c['flybys']} flybys, {c['total_time'] / DAY:.0f} d, "
          f"largest inclination {np.degrees(c['inc_max']):.1f} deg")

    print("Ganymede pi transfers at 5 km/s (first five):")
    for s in tours.pi_transfers(J["GANYMEDE"], 5.0)[:5]:
        print(f"  via {s['via']:9s} e = {s['e']:.3f}  inc = {np.degrees(s['inc']):5.1f} deg  tof = {s['tof'] / DAY:5.1f} d")

    L = tours.leveraging(J["GANYMEDE"], 3.0, 2, 1, 0.05)
    print(f"Ganymede 2:1 exterior leveraging: dv = 50 m/s changes v_inf 3.000 -> {L['vinf_out']:.3f} km/s "
          f"(gain {L['gain']:.1f})")

    k = tours.capture(J["IO"], 5.6, 4.0 * 71492.0, 200.0 * DAY, alt_min=892.0)
    print(f"Jupiter capture with an Io flyby at 892 km: burn {k['dv'] * 1e3:.0f} m/s, "
          f"{k['saving'] * 1e3:.0f} m/s less than without the flyby")

    e = tours.endgame(J["EUROPA"], 1.8, [(4, 3, 1.6), (5, 4, 1.4), (6, 5, 1.2), (7, 6, 1.0)], altitude=100.0)
    print(f"Europa endgame 1.8 -> 1.0 km/s: leveraging {e['dv_leveraging'] * 1e3:.0f} m/s over "
          f"{e['total_time'] / DAY:.0f} d, insertion {e['dv_insertion'] * 1e3:.0f} m/s, "
          f"total {e['dv_total'] * 1e3:.0f} m/s against {e['dv_direct'] * 1e3:.0f} m/s direct")


if __name__ == "__main__":
    main()
