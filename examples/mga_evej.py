"""Scenario A: Earth-Venus-Earth-Jupiter MGA-1DSM, launch 2030-2032, launcher v_inf up to 4 km/s (C3 <= 16), Jupiter
capture into rp = 12 RJ, e = 0.9. Patched conics on DE440 (SPICE)."""
import matplotlib.pyplot as plt
import numpy as np

from halo import constants as C
from halo import spice
from halo.mga import MGAProblem
from halo.optimise import optimise

mj = spice.et_to_mjd2000(spice.utc2et(["2030-01-01", "2032-12-31"]))
prob = MGAProblem(["EARTH", "VENUS", "EARTH", "JUPITER"], t0=(float(mj[0]), float(mj[1])),
                  tof=[(80, 400), (300, 700), (600, 1500)], encoding="mga-1dsm", arrival="orbit",
                  rp_target=12 * C.RADIUS["JUPITER"], e_target=0.9, vinf=(0.0, 4.0), add_vinf_dep=False)
res = optimise(prob, "jde", gens=3000, restarts=6, seed=0)
d = prob.decode(res.x)
print(f"total dv {res.f:.3f} km/s in {res.nfev} evaluations; TOF {d['tof_days'].sum():.0f} d")
for b, t, vi, vo, dv in zip(prob.sequence, d["epochs"], d["vinf_in"], d["vinf_out"], d["dv_nodes"]):
    print(f"  {b:8s} {spice.et2utc(spice.mjd2000_to_et(t), 'C', 0)}  vinf in {vi:6.3f} out {vo:6.3f}  dv {dv:6.3f}")
print("  DSMs [km/s]:", np.round(d["dv_dsm"], 3))
tr = prob.to_trajectory(res.x)
tr.save("evej_example.h5")

# Step 5: refine in the Sun-centred DE440 point-mass model (flybys integrated)
from halo.refine import refine_mga  # noqa: E402
ref, info = refine_mga(prob, res.x)
print(f"ephemeris refinement: converged={ref.converged} in {ref.iterations} iterations; "
      f"launch v_inf {info['vinf_dep']:.3f} km/s, DSMs {info['dsm_total']:.3f} km/s, JOI {info['dv_arr']:.3f} km/s, "
      f"total {info['total']:.3f} km/s (patched conics {res.f:.3f})")
rtr = ref.to_trajectory(n=300)
fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
for s in rtr.segments:
    X = info["eph"].to_dim(s.samples[:, 1:7])
    ax[0].plot(X[:, 0] / C.AU, X[:, 1] / C.AU, color="tab:orange", lw=2.5, alpha=0.5)
ax[0].plot([], [], color="tab:orange", lw=2.5, alpha=0.5, label="DE440 N-body refinement")
for s in tr.segments:
    ax[0].plot(s.samples[:, 1] / C.AU, s.samples[:, 2] / C.AU, "b", lw=1)
ax[0].plot([], [], "b", lw=1, label="patched conics")
for b, r in zip(prob.sequence, d["r"]):
    ax[0].plot(r[0] / C.AU, r[1] / C.AU, "o")
    ax[0].annotate(b.title(), (r[0] / C.AU, r[1] / C.AU), fontsize=8)
ax[0].plot(d["r_dsm"][:, 0] / C.AU, d["r_dsm"][:, 1] / C.AU, "r^", label="DSM")
ax[0].set(aspect="equal", xlabel="x [AU]", ylabel="y [AU]", title=f"EVEJ MGA-1DSM: {res.f:.2f} km/s")
ax[0].legend()
ax[1].semilogy(np.array(res.history) - res.f + 1e-4)
ax[1].set(xlabel="generation (best restart)", ylabel="f - f_best + 1e-4 [km/s]", title="jDE convergence")
fig.tight_layout()
fig.savefig("mga_evej.png", dpi=130)
print("wrote mga_evej.png")
