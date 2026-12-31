"""Unification + Scenario C: the Earth-Moon L2 southern NRHO (6.56 d) moved
from the CR3BP to the Earth-Moon-Sun ephemeris model (DE440) by multiple
shooting, then lunar south pole access (elevation >= 10 deg) over 33 days."""
import matplotlib.pyplot as plt
import numpy as np

from halo import coverage as cov
from halo import cr3bp, spice
from halo.models import CR3BP
from halo.shooting import ephemeris_to_synodic, transition

m = CR3BP.system("earth-moon")
fam = cr3bp.from_catalogue(m, "earth-moon", "halo", libr=2, branch="S")
P = np.array([o.period for o in fam.orbits])
o = fam.orbits[int(np.argmin(abs(P - 6.5627 * 86400 / m.tstar)))]
po = cr3bp.correct_symmetric(m, o.x0, o.period / 2, fix="jacobi", jacobi=o.catalogue["jacobi"])
et0 = spice.utc2et("2027-01-01T00:00:00")
r = transition(m, po.x0, po.period, 5, et0, bodies=("MOON", "SUN"), patches_per_rev=10)
print(f"transition: converged={r.converged} in {r.iterations} iterations, |F| = {r.residuals[-1]:.1e}, "
      f"max velocity jump {r.dv.max() * r.model.vstar * 1e6:.2e} mm/s")
tr = r.to_trajectory(n=200)
eph = cov.Ephem.from_trajectory(tr, center="MOON")
site = cov.GroundTarget("south pole", -89.9, 0.0, body="MOON")
t0, t1 = eph.span
w = cov.access_windows([cov.elevation(site, eph, 10.0)], t0, t1, step=120)
mt = cov.metrics(w, t0, t1)
print(f"south pole access: {mt['percent']:.1f}% of {(t1 - t0) / 86400:.1f} d, {mt['n_windows']} windows, "
      f"max gap {mt['max_gap'] / 3600:.1f} h")
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
cr = po.states(800).x
ax[0].plot(cr[:, 0], cr[:, 2], "k", lw=2, label="CR3BP NRHO")
for s in tr.segments:
    syn = ephemeris_to_synodic(r.model, s.samples[:, 1:7], s.samples[:, 0])
    ax[0].plot(syn[:, 0], syn[:, 2], "tab:orange", lw=0.6)
ax[0].plot([], [], "tab:orange", label="ephemeris (5 revs, rotating frame)")
ax[0].plot(1 - m.mu, 0, "o", color="grey")
ax[0].set(xlabel="x [LU]", ylabel="z [LU]", aspect="equal", title="NRHO: CR3BP vs Earth-Moon-Sun ephemeris")
ax[0].legend(fontsize=8)
tt = np.linspace(t0, t1, 3000)
el = cov.elevation(site, eph, 0.0)(tt)
ax[1].plot((tt - t0) / 86400, el)
ax[1].axhline(10, ls="--", color="k")
for a, b in w:
    ax[1].axvspan((a - t0) / 86400, (b - t0) / 86400, color="tab:green", alpha=0.15)
ax[1].set(xlabel="days from 2027-01-01", ylabel="elevation [deg]", title=f"South pole access: {mt['percent']:.0f}%")
fig.tight_layout()
fig.savefig("nrho_ephemeris_coverage.png", dpi=130)
print("wrote nrho_ephemeris_coverage.png")
