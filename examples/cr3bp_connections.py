"""Scenario B: Earth-Moon L1 Lyapunov/halo families, invariant manifolds and
planar L1-L2 heteroclinic connections at C = 3.15."""
import matplotlib.pyplot as plt
import numpy as np

from halo import cr3bp
from halo.models import CR3BP
from halo.propagate import section

m = CR3BP.system("earth-moon")

ly = cr3bp.lyapunov_family(m, "L1", n=60)
halo = cr3bp.halo_family(m, "L1", from_family=ly, n=60)
C = 3.15
a = cr3bp.lyapunov_family(m, "L1", n=40).at_jacobi(C)
b = cr3bp.lyapunov_family(m, "L2", n=40).at_jacobi(C)
sec = section(0, 1 - m.mu, 0, terminal=1)
Wu = cr3bp.manifold(a, stable=False, branch=-1, n=300, eps_km=30, t_max=8, events=[sec])
Ws = cr3bp.manifold(b, stable=True, branch=-1, n=300, eps_km=30, t_max=8, events=[sec])
conns = cr3bp.heteroclinic(Wu, Ws)
for c in conns:
    print(f"connection: y = {c.x_patch_a[1]:.6f}, vy = {c.x_patch_a[4]:.6f}, dv = {c.dv * 1e3:.2e} m/s")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].scatter(ly.jacobi, ly.period, c=np.log10(ly.stability), s=8, label="L1 Lyapunov")
ax[0].scatter(halo.jacobi, halo.period, c=np.log10(halo.stability), s=8, marker="^", label="L1 halo N")
bif = [x for x in ly.bifurcations if x[3] is not None][0][3]
ax[0].plot(bif.jacobi, bif.period, "rx", ms=10, label="tangent bifurcation")
ax[0].set(xlabel="Jacobi constant", ylabel="period [TU]", title="Families and bifurcation")
ax[0].legend(fontsize=8)
for W, col in ((Wu, "tab:red"), (Ws, "tab:green")):
    for x in W.tubes(n_traj=25, n=300):
        ax[1].plot(x[:, 0], x[:, 1], col, lw=0.4, alpha=0.6)
for c in conns[:1]:
    A, B = c.arcs()
    ax[1].plot(A.x[:, 0], A.x[:, 1], "k", lw=1.5)
    ax[1].plot(B.x[:, 0], B.x[:, 1], "k", lw=1.5)
for po in (a, b):
    s = po.states(400)
    ax[1].plot(s.x[:, 0], s.x[:, 1], "b", lw=1)
ax[1].plot(1 - m.mu, 0, "o", color="grey")
ax[1].set(xlim=(0.75, 1.25), ylim=(-0.18, 0.18), aspect="equal", title=f"W^u(L1), W^s(L2), connection, C = {C}")
for W, col, lab in ((Wu, "tab:red", "W^u(L1)"), (Ws, "tab:green", "W^s(L2)")):
    _, _, x = W.crossings(1)
    ax[2].plot(x[:, 1], x[:, 4], ".", color=col, ms=2, label=lab)
for c in conns:
    ax[2].plot(c.x_patch_a[1], c.x_patch_a[4], "k*", ms=12)
allv = np.concatenate([W.crossings(1)[2][:, 4] for W in (Wu, Ws)])
lo, hi = np.percentile(allv, [3, 97])
ax[2].set(xlabel="y", ylabel="vy", title="Section x = 1 - mu (arcs grazing the Moon clipped)",
          ylim=(lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo)))
ax[2].legend()
fig.tight_layout()
fig.savefig("cr3bp_connections.png", dpi=130)
print("wrote cr3bp_connections.png")
