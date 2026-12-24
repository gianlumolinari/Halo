"""Scenario A2: Earth-Didymos rendezvous porkchop against JPL SB Mission
Design Mode M (target ephemeris from Horizons)."""
import matplotlib.pyplot as plt
import numpy as np

from halo import smallbody as sb

t = sb.SmallBody.from_sbdb("65803")
print(t.card())
g = sb.mode_m("65803", 60000, 1000, 100, 800, 10)
t.load_spk("2022-12-01", "2028-06-01")
c = sb.compare_with_mode_m(t, g, maxrev=2)
print(f"JPL min {c['jpl_min']:.4f} at {c['jpl_cell']}, ours {c['ours_min']:.4f} at {c['ours_cell']}, "
      f"median |diff| {c['median_abs_diff']:.1e} km/s")
M = c["ours"]["vinf_dep"] + c["ours"]["vinf_arr"]
J = np.where(g["vinf_dep"] > 0, g["vinf_dep"] + g["vinf_arr"], np.nan)
lv = np.arange(np.floor(np.nanmin(M) * 2) / 2, np.nanmin(M) + 6, 0.5)
fig, ax = plt.subplots(figsize=(8, 5.5))
cf = ax.contourf(g["dep_mjd"], g["tof_days"], M.T, levels=lv, cmap="viridis")
ax.contour(g["dep_mjd"], g["tof_days"], J.T, levels=lv, colors="red", linewidths=0.6)
fig.colorbar(cf, label="v_inf,dep + v_inf,arr [km/s] (filled: halo, red: JPL Mode M)")
ax.set(xlabel="departure [MJD]", ylabel="time of flight [d]", title="Earth -> 65803 Didymos rendezvous")
fig.tight_layout()
fig.savefig("smallbody_didymos.png", dpi=130)
print("wrote smallbody_didymos.png")
