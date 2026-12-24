"""Cyclers and free orbit discovery in any CR3BP (halo.discovery and the
jobs behind the Cyclers and Orbit discovery pages)."""
import numpy as np
import pytest

from halo import cr3bp
from halo import discovery as D
from halo import workflows as S
from halo.models import CR3BP

Q = lambda *a, **k: None  # noqa: E731

# Ross and Roberts-Tsoukkas, AAS 25-621, Table 3: class -> (C max, C stable, T stable [d])
ROSS = {(1, 1): (3.151175879916394, 3.151175879508174, 44.7538),
        (2, 1): (3.129389531092325, 3.129389531088256, 84.5343),
        (3, 1): (3.161796247265416, 3.161784147013429, 64.3059),
        (3, 2): (3.182762785398336, 3.182762663084288, 77.8385),
        (3, 3): (3.183379082936385, 3.177224018696528, 78.9033)}
# largest differences accepted: C stable and T [d] (the paper rounds differently for (3,1) and (3,3):
# the ones listed are those of the independent MATLAB reproduction)
TOL = {(1, 1): (1e-10, 1e-3), (2, 1): (1e-10, 3e-3), (3, 1): (1e-6, 1e-3), (3, 2): (1e-8, 2e-3), (3, 3): (5e-6, 1e-2)}


def ross_model():
    return CR3BP(mu=1.2150584270572e-2, lstar=384400.0, tstar=27.321661 * 86400 / (2 * np.pi))


@pytest.mark.parametrize("klass", [(1, 1), (3, 1), (3, 2)])
def test_stable_cyclers_of_ross(klass):
    Cmax, Cst, T = ROSS[klass]
    best = np.inf
    for o in D.find_cyclers(ross_model(), C=[Cmax - 2e-4], n=4000, klass=klass, progress=Q):
        fam = D.follow(o, n=150)
        assert all(q.klass == klass for q in fam.members)
        assert max(q.defect for q in fam.members) < 1e-8
        for w in fam.windows:
            if abs(w["mid"].C - Cst) < best:
                best, mid = abs(w["mid"].C - Cst), w["mid"]
    dC, dT = TOL[klass]
    assert best < dC and abs(mid.period_days - T) < dT and abs(mid.nu) < 1e-3


@pytest.mark.parametrize("system", ["earth-moon", "jupiter-europa", "saturn-titan", "sun-jupiter", "sun-earth"])
def test_cyclers_in_every_kind_of_system(system):
    m = CR3BP.system(system)
    sysd = D.system_data(m)
    found = D.find_cyclers(m, C=D.energy_ladder(sysd, 2, 0.2, 0.3), n=1200, t_max=min(D.default_half_period(sysd), 100.0), progress=Q)
    assert found
    for o in found[:8]:
        assert o.is_cycler and o.prograde and not o.impact
        # independent check: the first half integrated alone ends perpendicular to the axis
        assert o.defect < 1e-7
        T, X = o.path(400)
        assert np.allclose(X[0], X[-1], atol=1e-12) and abs(T[-1] - o.period) < 1e-12
        assert np.abs(m.jacobi(X) - o.C).max() < 1e-8
        assert X[:, 0].min() < -m.mu < 1 - m.mu < X[:, 0].max()


def test_resonant_orbits_close_in_the_system_s_own_period():
    for system in ("earth-moon", "sun-jupiter", "jupiter-europa"):
        m = CR3BP.system(system)
        found = D.find_resonant(m, 2, 1, progress=Q)
        assert found
        for o in found:
            assert o.w1 == 1 and abs(o.period / (2 * np.pi) - 1) < 0.1 and o.d2 <= 3.0 * D.system_data(m).hill
            if abs(o.nu) < 50:
                assert o.orbit().periodicity_error() < 1e-7


def test_free_search_meets_the_lyapunov_family_and_its_halo_branch():
    m = CR3BP.system("earth-moon")
    o = next(q for q in D.discover(m, C=[3.15], region="libration", progress=Q) if q.kind == "about L1")
    family = cr3bp.lyapunov_family(m, "L1", n=60)
    assert abs(o.period - family.at_jacobi(3.15).period) < 1e-8
    halo = next(b[3].jacobi for b in family.bifurcations if "tangent" in b[1])       # found another way
    fam = D.follow(o, n=80)
    vert = [q for n, q, _ in fam.marks if n.startswith("vertical (ν_z = +1")]
    assert min(abs(q.C - halo) for q in vert) < 1e-6
    b = D.vertical_branches(fam, n=12)
    assert any(np.abs([q.x0[2] for q in f.orbits]).max() > 0.01 for f in b)


def test_stability_index_of_the_half_orbit_matches_the_full_monodromy():
    m = CR3BP.system("earth-moon")
    for o in D.find_resonant(m, 3, 1, progress=Q)[:4]:
        tr = np.trace(o.orbit().monodromy)                      # = 2 + 2 nu + 2 nu_z
        assert tr == pytest.approx(2 + 2 * o.nu + 2 * o.nu_z, rel=1e-4, abs=1e-4)


@pytest.mark.parametrize("system", ["sun-earth", "jupiter-io", "saturn-enceladus", "neptune-triton", "pluto-charon"])
def test_known_families_in_small_and_large_mass_ratios(system):
    for kind in ("lyapunov", "halo-N", "vertical", "dro"):
        f = S.family(system, "L1", kind, n=30, progress=Q)
        assert len(f) == 30 and max(o.periodicity_error() for o in f.orbits[::10]) < 1e-6
        if kind == "halo-N":                                    # a real halo, not the planar family it leaves
            assert min(abs(o.x0[2]) for o in f.orbits[8:]) > 1e-5


def test_manifold_flow_runs_towards_and_away_from_the_orbit():
    po = cr3bp.lyapunov_family(CR3BP.system("earth-moon"), "L1", n=30)[10]
    arcs = S.manifold_flow(S.manifold_tubes(po, stable=True, unstable=True, branches=(1,), n_traj=12, t_max=3.0, progress=Q))
    X = po.states(400).x[:, :3]
    near = lambda P: np.array([np.linalg.norm(X - p, axis=1).min() for p in P])  # noqa: E731
    for a in arcs:
        first, last = near(a["P"][:, 0]).max(), near(a["P"][:, -1]).max()
        assert (last < 1e-3 < first) if a["stable"] else (first < 1e-3 < last)
