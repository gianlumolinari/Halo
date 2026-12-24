"""Connections along invariant manifolds (halo.manifold_links) and the page that uses them."""
import numpy as np
import pytest

from halo import manifold_links as ML
from halo.models import CR3BP
from halo.propagate import propagate

EM = CR3BP.system("earth-moon")


@pytest.fixture(scope="module")
def pair():
    return ML.lyapunov(EM, "L1", C=3.15), ML.lyapunov(EM, "L2", C=3.15)


def _check_natural(c, m):
    """A connection is one continuous trajectory: the unstable arc ends where the stable arc
    (followed backward from orbit B) ends, in position and velocity, and the energy is the orbit's."""
    A, B = c.arcs(50)
    assert np.linalg.norm(A.x[-1] - B.x[-1]) < 1e-6
    assert abs(m.jacobi(A.x[-1]) - c.orbit_a.jacobi) < 1e-6
    # followed on from the patch for the remaining time, it comes back to within the seed offset of orbit B
    end = propagate(m, A.x[-1], 0.0, -c.t_b).xf
    d = np.min(np.linalg.norm(c.orbit_b.states(2000).x[:, :3] - end[:3], axis=1))
    assert d * m.lstar < 500.0                     # km; the seed offset is 50 km, amplified along the stable arc


def test_branch_selection(pair):
    a, b = pair
    assert ML.libration_point(a) == "L1" and ML.libration_point(b) == "L2"
    # the two branches of each manifold go to opposite sides
    assert ML.branch_into(a, False, "secondary") == -ML.branch_into(a, False, "primary")
    assert ML.branch_into(b, True, "secondary") == -ML.branch_into(b, True, "outside")
    with pytest.raises(ValueError):
        ML.branch_into(a, False, "outside")
    with pytest.raises(ValueError):
        ML.branch_into(b, True, "primary")


def test_heteroclinic_both_directions(pair):
    a, b = pair
    for src, dst in ((a, b), (b, a)):
        r = ML.connect(src, dst, realm="secondary", n=160)
        assert r["kind"] == "heteroclinic" and len(r["connections"]) >= 2
        for c in r["connections"][:2]:
            assert c.dv < 1e-6                                     # km/s: no manoeuvre
            _check_natural(c, EM)
        # the transfer crosses the Moon's region: it passes x = 1 - mu
        A, _ = r["connections"][0].arcs(200)
        assert abs(A.x[-1, 0] - (1.0 - EM.mu)) < 1e-8


def test_planar_orbits_of_different_energy(pair):
    """No natural connection: the manifolds are joined in position on the section with a manoeuvre,
    which is at least the speed difference the two Jacobi constants give at that point."""
    a, _ = pair
    Cb = 3.14
    r = ML.connect(a, ML.lyapunov(EM, "L2", C=Cb), n=160)
    assert r["unequal"] and not r["spatial"] and len(r["connections"]) >= 2
    dv = [c.dv for c in r["connections"]]
    assert dv == sorted(dv) and 1e-3 < dv[0] < 0.02                 # km/s
    mu = EM.mu
    for c in r["connections"][:3]:
        A, B = c.arcs(20)
        X = A.x[-1]
        assert np.linalg.norm(X[:3] - B.x[-1, :3]) < 1e-9 and abs(X[0] - (1.0 - mu)) < 1e-9
        assert abs(EM.jacobi(X) - a.jacobi) < 1e-6 and abs(EM.jacobi(B.x[-1]) - Cb) < 1e-6
        om = 0.5 * (X[0]**2 + X[1]**2) + (1 - mu) / np.hypot(X[0] + mu, X[1]) + mu / np.hypot(X[0] - 1 + mu, X[1])
        bound = abs(np.sqrt(2 * om - a.jacobi) - np.sqrt(2 * om - Cb)) * EM.vstar
        assert c.dv >= bound - 1e-9
    assert dv[0] < 1.05 * 0.0073                                    # the best one is close to its bound


def test_homoclinic_in_each_region(pair):
    a, b = pair
    for po, realm in ((a, "secondary"), (a, "primary"), (b, "outside")):
        r = ML.connect(po, realm=realm, n=160)
        assert r["kind"] == "homoclinic" and r["connections"], realm
        c = r["connections"][0]
        assert c.dv < 1e-6 and c.tof > po.period
        _check_natural(c, EM)
        A, B = c.arcs(300)
        x = np.r_[A.x[:, 0], B.x[:, 0]]
        if realm == "primary":
            assert x.min() < -EM.mu                                 # goes round the Earth
        if realm == "outside":
            assert x.min() < -1.0 and np.max(np.hypot(A.x[:, 0], A.x[:, 1])) > 1.3


def test_other_systems():
    for name in ("sun-earth", "jupiter-europa"):
        m = CR3BP.system(name)
        a = ML.lyapunov(m, "L1", ax_km=None)
        from halo import cr3bp
        f1, f2 = cr3bp.lyapunov_family(m, "L1", n=60), cr3bp.lyapunov_family(m, "L2", n=60)
        lo, hi = max(f1.jacobi.min(), f2.jacobi.min()), min(f1.jacobi.max(), f2.jacobi.max())
        C = hi - 0.15 * (hi - lo)
        r = ML.connect(f1.at_jacobi(C), f2.at_jacobi(C), n=160)
        assert r["connections"], name
        _check_natural(r["connections"][0], m)
        del a


def test_spatial_families_and_connections():
    """Halo and vertical orbits: the manifolds are matched in position on the section; the
    velocity difference there is the manoeuvre, at the orbits' common energy."""
    h1, h2 = ML.family(EM, "L1", "halo (north)"), ML.family(EM, "L2", "halo (north)")
    for fam in (h1, h2, ML.family(EM, "L1", "vertical")):
        assert len(fam) > 10 and min(o.stability for o in fam.orbits) >= 1.5
        assert np.all(np.diff(fam.jacobi) < 0)                      # one orbit per energy
    s2 = ML.family(EM, "L2", "halo (south)")
    assert h2[5].x0[2] * s2[5].x0[2] < 0                            # mirror images in z
    C = ML.common_jacobi(h1, h2, 0.1)
    a, b = h1.at_jacobi(C), h2.at_jacobi(C)
    assert not ML.is_planar(a) and abs(a.jacobi - b.jacobi) < 1e-9
    r = ML.connect(a, b, n=160)
    assert r["spatial"] and r["kind"] == "heteroclinic" and len(r["connections"]) >= 3
    dv = [c.dv for c in r["connections"]]
    assert dv == sorted(dv) and 0.2 < dv[0] < 0.5                   # km/s: both northern, far from natural
    rs = ML.connect(a, ML.family(EM, "L2", "halo (south)").at_jacobi(C), n=160)
    assert 0.02 < rs["connections"][0].dv < 0.2                     # to the southern halo it is cheaper
    c = r["connections"][0]
    A, B = c.arcs(50)
    assert np.linalg.norm(A.x[-1, :3] - B.x[-1, :3]) < 1e-8         # same point
    assert abs(A.x[-1, 0] - (1.0 - EM.mu)) < 1e-8                   # on the section
    assert abs(np.linalg.norm(A.x[-1, 3:] - B.x[-1, 3:]) * EM.vstar - c.dv) < 1e-12
    for X in (A.x[-1], B.x[-1]):                                    # both arcs at the orbits' energy
        assert abs(EM.jacobi(X) - C) < 1e-6
    assert np.abs(A.x[:, 2]).max() * EM.lstar > 1000.0              # out of the plane
    # homoclinic on a halo, and a planar orbit to a halo
    rh = ML.connect(h1.at_jacobi(3.05), n=160)
    assert rh["kind"] == "homoclinic" and rh["connections"] and rh["connections"][0].tof > 2.0
    ly = ML.family(EM, "L1", "Lyapunov")
    rm = ML.connect(ly.at_jacobi(C), b, n=160)
    assert rm["spatial"] and rm["connections"]


def test_energy_scan():
    v1, v2 = ML.family(EM, "L1", "vertical"), ML.family(EM, "L2", "vertical")
    s = ML.scan_energy(v1, v2, steps=6, refine=False, exact=False, n=120)
    assert len(s["jacobi"]) == 6 and not s["natural"] and np.isfinite(s["dv"]).sum() >= 4
    best = s["best"]["connections"][0]
    assert abs(best.dv - np.nanmin(s["dv"])) < 1e-12
    a, b = s["orbits"]
    assert abs(a.jacobi - s["jacobi"][int(np.nanargmin(s["dv"]))]) < 1e-9 and abs(a.jacobi - b.jacobi) < 1e-9


def test_more_families():
    for L, kind in (("L1", "axial"), ("L2", "axial"), ("L1", "far halo (north)")):
        fam = ML.family(EM, L, kind)
        C = fam.jacobi
        assert len(fam) >= 20 and min(o.stability for o in fam.orbits) >= 1.5
        assert np.all(np.diff(C) < 0) or np.all(np.diff(C) > 0)
        assert not ML.is_planar(fam[len(fam) // 2]) and fam[len(fam) // 2].periodicity_error() < 1e-8
    # axial orbits are symmetric about the x axis, not about the plane y = 0 as halo orbits are
    x = ML.family(EM, "L1", "axial")[30].states(400).x
    assert abs(x[:, 2].max() + x[:, 2].min()) < 1e-3 * np.ptp(x[:, 2])
    with pytest.raises(ValueError):
        ML.family(EM, "L1", "butterfly")


def test_natural_spatial_connection_by_solving_for_the_energy():
    """An L1 halo orbit back to itself round the Earth: at C = 3.1312 the best connection needs a few
    m/s; solving for the energy as well gives one with none, checked as a continuous trajectory."""
    h1 = ML.family(EM, "L1", "halo (north)")
    r = ML.connect(h1.at_jacobi(3.1312), realm="primary", n=120)
    start = r["connections"][0]
    assert 1e-4 < start.dv < 0.02                                    # km/s
    q = ML.natural(h1, None, start)
    assert q is not None and q.natural and q.dv < 1e-7 and abs(q.jacobi - 3.1312) < 1e-3
    _check_natural(q, EM)
    A, _ = q.arcs(300)
    assert A.x[:, 0].min() < -EM.mu and np.abs(A.x[:, 2]).max() * EM.lstar > 5000.0   # round the Earth, out of plane
    # no zero near a start that only has a non-zero minimum: None, not a false positive
    v1, v2 = ML.family(EM, "L1", "vertical"), ML.family(EM, "L2", "vertical")
    rv = ML.connect(v1.at_jacobi(3.0873), v2.at_jacobi(3.0873), n=120)
    assert ML.natural(v1, v2, rv["connections"][0]) is None


def test_halo_patch_between_two_systems():
    out = ML.search_systems("earth-moon", "sun-earth", "L2 halo (north)", "L2 halo (north)", 0.3)
    r = out["res"]
    assert r["found"] and r["spatial"] and r["body"] == "EARTH"
    assert r["r_gap"] < 1e-3 and r["z_gap"] < 1e-3 and abs(r["z_patch"]) > 1000.0     # same point, off the plane [km]
    pa, pb = r["patch_a"], r["patch_b"]
    assert abs(np.linalg.norm([pa["vr"] - pb["vr"], pa["vt"] - pb["vt"], pa["vz"] - pb["vz"]]) - r["dv"]) < 1e-12
    assert 0.01 < r["dv"] < 1.0
    v = ML.inertial_view(r)
    assert v["arc_a"].shape[1] == 3 and np.linalg.norm(v["arc_a"][-1] - v["arc_b"][0]) < 1e-3


def test_patch_between_two_systems():
    a = ML.lyapunov(EM, "L2", ax_km=5000.0)
    b = ML.lyapunov(CR3BP.system("sun-earth"), "L2", ax_km=150000.0)
    assert ML.shared_body(a.model, b.model) == ("EARTH", 0, 1)
    r = ML.connect_systems(a, b)
    assert r["found"] and r["body"] == "EARTH"
    assert r["dv"] < 0.05                                           # km/s: the two tubes nearly meet
    pa, pb = r["patch_a"], r["patch_b"]
    assert abs(pa["r"] - pb["r"]) < 1e-3                            # same distance from the Earth
    assert abs(np.hypot(pa["vr"] - pb["vr"], pa["vt"] - pb["vt"]) - r["dv"]) < 1e-12
    assert r["r_patch"] > 384400.0                                   # beyond the Moon's orbit
    v = ML.inertial_view(r)
    assert np.linalg.norm(v["arc_a"][-1] - v["arc_b"][0]) < 1e-3     # the two arcs meet at the patch [km]
    # the patch point of A is a true point of its trajectory: energy of orbit A in its own system
    m = a.model
    T, i = r["tube_a"], r["i_a"]
    x = propagate(m, T["states"][i, pa["keep"]], T["ts"][pa["keep"]], pa["t"] / m.tstar).xf
    assert abs(m.jacobi(x) - a.jacobi) < 1e-8
    # two moons of one planet share the planet
    g = ML.lyapunov(CR3BP.system("jupiter-ganymede"), "L1", ax_km=8000.0)
    e = ML.lyapunov(CR3BP.system("jupiter-europa"), "L2", ax_km=5000.0)
    r2 = ML.connect_systems(g, e)
    assert r2["found"] and r2["body"] == "JUPITER" and 0.3 < r2["dv"] < 2.0
    assert CR3BP.system("jupiter-europa").lstar < r2["r_patch"] < CR3BP.system("jupiter-ganymede").lstar
    # no shared body
    r3 = ML.connect_systems(a, e)
    assert not r3["found"] and "share no body" in r3["message"]
