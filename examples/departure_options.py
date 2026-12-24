"""Departure options: Sun-Earth L2 manifold-aware porkchop to Mars, and the
lunar gravity-assist departure node against a direct departure."""
import matplotlib.pyplot as plt
import numpy as np

from halo import cr3bp, spice
from halo import departure as dp
from halo.models import CR3BP

se = CR3BP.from_bodies("SUN", "EARTH")
fam = cr3bp.lyapunov_family(se, "L2", n=40, ax_km=1e5)
Ay = np.array([o.dimensional()["Ay_km"] for o in fam.orbits])
po = fam[int(np.argmin(abs(Ay - 6e5)))]
dep = np.linspace(9700, 10200, 101)
tof = np.linspace(120, 400, 57)
mp = dp.manifold_porkchop(po, "MARS", dep, tof, branch=1, n=120, exit_radius_km=3e6)
print(f"L2 Lyapunov Ay = {po.dimensional()['Ay_km']:.0f} km; manifold transit to 3e6 km: "
      f"{np.median(mp['transit_days']):.0f} d (median)")
print(f"best cell: manifold {np.nanmin(mp['manifold_cost']):.3f} km/s, direct {np.nanmin(mp['direct_cost']):.3f} km/s "
      "(departure impulse + arrival v_inf; L2 insertion and transit time not included)")
et = spice.utc2et("2027-03-01")
d = np.array([0.6, 0.7, 0.2]) / np.linalg.norm([0.6, 0.7, 0.2])
V = np.linspace(0.8, 2.6, 10)
direct, lga = [], []
for v in V:
    r = dp.lga_departure(v * d, et, window_days=8)
    direct.append(r["direct_dv"])
    lga.append(r["lga"]["total_dv"] if r["lga"] else np.nan)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
lv = np.arange(4.5, 9.01, 0.25)
cf = ax[0].contourf(dep, tof, mp["manifold_cost"].T, levels=lv, cmap="viridis", extend="max")
ax[0].contour(dep, tof, mp["direct_cost"].T, levels=lv[::2], colors="red", linewidths=0.7)
fig.colorbar(cf, ax=ax[0], label="departure impulse + v_inf,arr [km/s]")
ax[0].set(xlabel="departure from 3e6 km [MJD2000]", ylabel="TOF [d]",
          title="Earth -> Mars: SE L2 manifold departure (filled) vs direct v_inf (red)")
ax[1].plot(V, direct, "k-o", label="direct (LEO perigee burn)")
ax[1].plot(V, lga, "b-s", label="TLI + lunar flyby")
ax[1].set(xlabel="required v_inf at Earth [km/s]", ylabel="Delta-v from 200 km LEO [km/s]",
          title="Lunar gravity-assist departure node (March 2027)")
ax[1].legend()
fig.tight_layout()
fig.savefig("departure_options.png", dpi=130)
print("wrote departure_options.png")
for v, a, b in zip(V, direct, lga):
    print(f"  v_inf {v:.2f}: direct {a:.3f}, LGA {b:.3f}, saving {1e3 * (a - b):6.0f} m/s")
