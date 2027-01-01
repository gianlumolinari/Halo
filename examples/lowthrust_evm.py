"""Low thrust: Earth-Venus-Mars rendezvous with Sims-Flanagan legs and an
unpowered Venus flyby (MGA-LT), seeded from a ballistic patched-conic
solution. 1500 kg, 0.5 N, Isp 3000 s, launcher v_inf <= 2 km/s."""
import matplotlib.pyplot as plt
import numpy as np

from halo import constants as C
from halo import spice
from halo.lowthrust import MGALowThrust, Spacecraft
from halo.mga import MGAProblem
from halo.optimise import optimise

t0 = float(spice.et_to_mjd2000(spice.utc2et("2028-06-01")))
mga = MGAProblem(["EARTH", "VENUS", "MARS"], t0=(t0 - 200, t0 + 200), tof=[(100, 400), (150, 600)],
                 encoding="mga", arrival="rendezvous", vinf_free=2.0)
ro = optimise(mga, "jde", gens=400, seed=0)
print(f"ballistic E-V-M (powered flybys, rendezvous): {ro.f:.3f} km/s")
lt = MGALowThrust(["EARTH", "VENUS", "MARS"], (t0 - 200, t0 + 200), [(100, 400), (150, 600)],
                  Spacecraft(1500.0, 0.5, 3000.0), nseg=10, vinf_max=2.0)
r = lt.solve(lt.guess_from_mga(mga, ro.x), maxiter=1000)
print(f"low thrust: feasible={r['feasible']}, final mass {r['m_final']:.1f} kg "
      f"(propellant {1500 - r['m_final']:.1f} kg), TOF {np.round(r['tof'])} d, launch v_inf {r['vinf_dep']:.2f} km/s")
fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
for (leg, u, m1) in lt.legs(r["z"]):
    tr = leg.to_trajectory(u, m1, n_per_arc=10)
    for k, s in enumerate(tr.segments):
        ax[0].plot(s.samples[:, 1] / C.AU, s.samples[:, 2] / C.AU, "b", lw=1)
    t_mid = leg.t0 + (np.arange(leg.nseg) + 0.5) * leg.dt
    ax[1].step((t_mid - lt.unpack(r["z"])[0][0] * 86400) / 86400, np.linalg.norm(u, axis=1), where="mid")
for b, t in zip(lt.seq, r["epochs"]):
    p = lt.state(b, t)
    ax[0].plot(p[0] / C.AU, p[1] / C.AU, "o")
    ax[0].annotate(b.title(), (p[0] / C.AU, p[1] / C.AU), fontsize=8)
ax[0].set(aspect="equal", xlabel="x [AU]", ylabel="y [AU]", title=f"E-V-M low thrust: {r['m_final']:.0f} kg final")
ax[1].set(xlabel="days from launch", ylabel="throttle |u|", ylim=(0, 1.05), title="Throttle per segment")
fig.tight_layout()
fig.savefig("lowthrust_evm.png", dpi=130)
print("wrote lowthrust_evm.png")
