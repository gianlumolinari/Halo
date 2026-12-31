"""Quasi-periodic tori (GMOS) around an Earth-Moon L2 southern halo."""
import json
from pathlib import Path

import numpy as np
import pytest

from halo import cr3bp, tori
from halo.models import CR3BP

EM = CR3BP.system("earth-moon")
CAT = json.loads((Path(__file__).parent / "data" / "jpl_periodic_subset.json").read_text(encoding="utf-8"))


def test_fourier_rotation_is_exact_for_band_limited_circles():
    N = 25
    th = 2 * np.pi * np.arange(N) / N
    U = np.column_stack([np.cos(3 * th), np.sin(5 * th) + 0.2, np.cos(th) * 0.1, th * 0, np.sin(2 * th), np.cos(7 * th)])
    Q, dQ, D = tori.fourier_ops(N, 0.7)
    ref = np.column_stack([np.cos(3 * (th + .7)), np.sin(5 * (th + .7)) + 0.2, np.cos(th + .7) * 0.1, th * 0,
                           np.sin(2 * (th + .7)), np.cos(7 * (th + .7))])
    assert np.abs(Q @ U - ref).max() < 1e-12
    assert np.abs(D @ U[:, 0] + 3 * np.sin(3 * th)).max() < 1e-11


def test_quasi_halo_tori_invariance_and_small_amplitude_limit():
    v = [float(s) for s in CAT["halo-2-S"]["data"][4]]
    po = cr3bp.correct_symmetric(EM, np.array(v[:6]), v[7] / 2, fix="jacobi", jacobi=v[6])
    alpha, _ = tori.center_mode(po)
    fam = tori.torus_family(po, [1e-4, 1e-3, 3e-3], N=25)
    for c in fam:
        assert c.residual < 1e-10
        assert c.invariance_error() < 1e-8          # off the sample grid
        assert abs(c.T - po.period) < 1e-12
    # rotation number tends to the centre eigenvalue angle of the monodromy
    assert abs(fam[0].rho - alpha) < 1e-6
    assert abs(fam[-1].rho - alpha) > abs(fam[0].rho - alpha)


def test_vertical_quasi_dro_tori():
    """Planar DRO (catalogue member at C = 2.876): tori from its out-of-plane
    centre mode, continued to ~1e4 km out of plane."""
    v = [float(s) for s in CAT["dro-None-None"]["data"][10]]
    po = cr3bp.correct_symmetric(EM, np.array(v[:6]), v[7] / 2, fix="jacobi", jacobi=v[6])
    alpha, w = tori.center_mode(po, "vertical")
    assert np.linalg.norm(w[[2, 5]]) > 0.5 * np.linalg.norm(w)
    fam = tori.torus_family(po, [1e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2], N=25, mode="vertical")
    for c in fam:
        assert c.residual < 1e-10
        assert c.invariance_error() < 1e-9
    assert abs(fam[0].rho - alpha) < 1e-6
    assert np.abs(fam[-1].U[:, 2]).max() * EM.lstar > 5e3       # km out of plane


def test_small_dro_tori_with_amplitude_condition():
    """Small DRO (C = 3.334, centre angles 0.2755 in plane / 0.2605 out of
    plane): fixing T and the guess's Jacobi constant has no solution; fixing
    T and the amplitude gives tori from both centre modes. With T free and the
    Jacobi condition the out-of-plane guess collapses onto the periodic orbit
    (rejected)."""
    import pytest
    v = [float(s) for s in CAT["dro-None-None"]["data"][12]]
    po = cr3bp.correct_symmetric(EM, np.array(v[:6]), v[7] / 2, fix="jacobi", jacobi=v[6])
    with pytest.raises(RuntimeError):
        tori.torus_family(po, [1e-4], N=25, mode="planar", fix_T=True)
    with pytest.raises(RuntimeError, match="collapsed"):
        tori.torus_family(po, [1e-4], N=25, mode="vertical", fix_T=False)
    amps = np.geomspace(1e-4, 1.2e-3, 10)
    for mode in ("planar", "vertical"):
        alpha, _ = tori.center_mode(po, mode)
        fam = tori.torus_family(po, amps, N=25, mode=mode, condition="amplitude", max_halvings=8)
        for c in fam:
            assert c.residual < 1e-10 and c.invariance_error() < 1e-9
            assert abs(c.T - po.period) < 1e-12
        assert 0.7 * amps[-1] < fam[-1].amplitude < 1.3 * amps[-1]           # ~460 km
        assert abs(fam[0].rho - alpha) < 1e-4
        assert (np.abs(fam[-1].U[:, 2]).max() > 0.5 * amps[-1]) == (mode == "vertical")


def test_torus_of_given_energy_and_its_unstable_manifold():
    """L1 quasi-halo at C = 3.10 exactly (T free, Jacobi and amplitude
    conditions), its hyperbolic bundle and the first crossings of its
    unstable manifold with x = 1 - mu."""
    from halo.propagate import propagate_batch, section
    po = cr3bp.halo_family(EM, "L1", n=40).at_jacobi(3.10)
    c = tori.torus_family(po, list(np.geomspace(1e-4, 1.2e-3, 8)), N=25, fix_T=False,
                          condition="jacobi+amplitude", C=3.10)[-1]
    assert abs(c.jacobi - 3.10) < 1e-12 and c.residual < 1e-10 and c.invariance_error() < 1e-9
    assert 0.7 * 1.2e-3 < c.amplitude < 1.3 * 1.2e-3
    lam, W = tori.hyperbolic_bundle(c, stable=False)
    lam_po = np.abs(po.eig()[0]).max()
    assert abs(lam / lam_po - 1) < 0.01                         # small torus: close to the halo's
    # invariant bundle: Phi(theta) W(theta) = lam W(theta + rho)
    b = propagate_batch(EM, c.U, 0.0, c.T, stm=True)
    lhs = np.array([b.stm[j] @ W[j] for j in range(c.N)])
    rhs = lam * tori._interp(c.N, W, 2 * np.pi * np.arange(c.N) / c.N + c.rho)
    assert np.abs(lhs - rhs).max() < 1e-8 * np.abs(lhs).max()
    sec = section(0, 1 - EM.mu, 0, terminal=1)
    m = tori.torus_manifold(c, stable=False, sign=1.0, eps=1e-4, n_theta=20, n_s=6, events=[sec], t_max=8.0)
    assert np.isfinite(m.t).all()
    assert np.allclose(m.x[..., 0], 1 - EM.mu, atol=1e-10)
    assert np.abs(EM.jacobi(m.x.reshape(-1, 6)) - 3.10).max() < 1e-5   # seeds displaced by eps


@pytest.mark.slow
def test_torus_manifold_connection_lowers_the_halo_patch_dv():
    """L1/L2 quasi-halos (468 km) at C = 3.10: a position-continuous
    connection between their manifolds, started at the phases of the halo
    connection, needs less Delta-v than the halo one (204.6 vs 208.9 m/s)."""
    from halo.propagate import section
    C = 3.10
    sec = section(0, 1 - EM.mu, 0, terminal=1)
    moon = (1 - EM.mu, 0, 0)
    pa = cr3bp.halo_family(EM, "L1", n=40).at_jacobi(C)
    pb = cr3bp.halo_family(EM, "L2", branch="S", n=40).at_jacobi(C)
    Wu = cr3bp.manifold_toward(pa, stable=False, point=moon, events=[sec], n=300, eps_km=30, t_max=8)
    Ws = cr3bp.manifold_toward(pb, stable=True, point=moon, events=[sec], n=300, eps_km=30, t_max=8)
    hc = min([c for c in cr3bp.heteroclinic(Wu, Ws, planar=False) if c.converged], key=lambda c: c.dv)
    ms = []
    for po, st in ((pa, False), (pb, True)):
        c = tori.torus_family(po, list(np.geomspace(1e-4, 1.2e-3, 10)), N=25, fix_T=False,
                              condition="jacobi+amplitude", C=C)[-1]
        ms.append(tori.torus_manifold(c, stable=st, sign=1.0, eps=1e-4, n_theta=8, n_s=4, events=[sec], t_max=8.0))
    r = tori.patched_connection(ms[0], ms[1], [0.0, hc.tau_a / pa.period, 0.0, hc.tau_b / pb.period], [sec])
    assert r["gap"] * EM.lstar < 1e-3                                   # km
    dv, dv_halo = r["dv"] * EM.vstar, hc.dv
    assert dv < dv_halo - 1e-3                                          # km/s
    assert 0.19 < dv < 0.21


def test_pseudo_arclength_torus_continuation_at_fixed_energy():
    """L2 quasi-halos at C = 3.10: natural-parameter continuation in amplitude
    stops near 600-750 km; pseudo-arclength continuation passes it."""
    po = cr3bp.halo_family(EM, "L2", branch="S", n=40).at_jacobi(3.10)
    c0 = tori.torus_family(po, list(np.geomspace(1e-4, 1.2e-3, 10)), N=25, fix_T=False,
                           condition="jacobi+amplitude", C=3.10)[-1]
    fam = tori.torus_continuation(c0, n=40, ds=2e-3, ds_max=0.02, amplitude_max=0.012)
    assert fam[-1].amplitude * EM.lstar > 4000                       # km
    for c in fam[::5]:
        assert abs(c.jacobi - 3.10) < 1e-10 and c.invariance_error() < 1e-9


def test_natural_spatial_connection_between_l1_and_l2_quasi_halos():
    """Natural (zero-Delta-v) heteroclinic connection at C = 3.10 between the
    unstable manifold of an L1 quasi-halo (21,446 km) and the stable manifold
    of an L2 quasi-halo (21,591 km), found by continuation in the two torus
    sizes from the halo connection (examples/torus_connection.py); the tori,
    bundles and connection parameters are stored in the fixture."""
    from pathlib import Path

    from halo.propagate import propagate, section
    d = np.load(Path(__file__).parent / "data" / "torus_connection_c310.npz")
    ca = tori.InvariantCircle(EM, d["Ua"], float(d["Ta"]), float(d["rhoa"]))
    cb = tori.InvariantCircle(EM, d["Ub"], float(d["Tb"]), float(d["rhob"]))
    for c in (ca, cb):
        assert abs(c.jacobi - 3.10) < 1e-9 and c.invariance_error() < 1e-8
    assert ca.amplitude * EM.lstar > 1.5e4 and cb.amplitude * EM.lstar > 1.5e4
    sa = section(0, 1 - EM.mu, 1, terminal=1)
    sb = section(0, 1 - EM.mu, -1, terminal=1)
    ma = tori.torus_manifold(ca, stable=False, eps=1e-4, n_theta=4, n_s=2, events=[sa], t_max=12.0, W_ref=d["Wa"])
    mb = tori.torus_manifold(cb, stable=True, eps=1e-4, n_theta=4, n_s=2, events=[sb], t_max=12.0, W_ref=d["Wb"])
    r = tori.patched_connection(ma, mb, d["p"] + 1e-4, [sa], t_max=12.0, events_b=[sb], t_near=tuple(d["t"]),
                                natural=True)
    assert r["gap"] * EM.lstar < 1e-4                    # km
    assert r["dv"] * EM.vstar < 1e-6                     # km/s: no impulse
    # one propagation from the L1-side seed through the patch to the L2-side seed
    xa = ma.seeds(np.array([r["p"][0]]), np.array([r["p"][1]]))[0]
    xb = mb.seeds(np.array([r["p"][2]]), np.array([r["p"][3]]))[0]
    s = propagate(EM, xa, 0.0, r["t_a"] - r["t_b"], rtol=1e-13, atol=1e-13)
    assert np.linalg.norm(s.xf[:3] - xb[:3]) * EM.lstar < 50.0      # km after ~30 days (manifold sensitivity)


def _halo(k=4):
    v = [float(s) for s in CAT["halo-2-S"]["data"][k]]
    return cr3bp.correct_symmetric(EM, np.array(v[:6]), v[7] / 2, fix="jacobi", jacobi=v[6])


def test_torus_in_pieces_has_the_energy_and_the_size_asked_for():
    po = _halo()
    alpha, _ = tori.center_mode(po)
    last = None
    for A in (1e-3, 5e-3, 1e-2):
        c, U, history = tori.torus_about(po, A)
        assert history[-1] < 1e-10 and tori._off_grid(U, c) < 1e-8
        assert abs(c.jacobi - po.jacobi) < 1e-9 and abs(c.amplitude / A - 1) < 0.03
        assert U.shape[1:] == (c.N, 6)
        d = abs(c.rho - alpha)
        # the angle and the time differ from those of the orbit by the square of the size
        assert last is None or abs(np.log(d / last[0]) / np.log(A / last[1]) - 2) < 0.15
        last = d, A
    with pytest.raises(RuntimeError, match="found up to"):
        tori.torus_about(po, 0.2)
    assert 0 < tori.torus_about(po, 0.2, partial=True)[0].amplitude < 0.2


def test_a_flight_on_a_stable_torus_stays_there():
    """SciPy flies ten revolutions from one point of the torus about a distant retrograde orbit: after each it is at the next angle."""
    from scipy.integrate import solve_ivp
    v = [float(s) for s in CAT["dro-None-None"]["data"][10]]
    po = cr3bp.correct_symmetric(EM, np.array(v[:6]), v[7] / 2, fix="jacobi", jacobi=v[6])
    c, U, _ = tori.torus_about(po, 8e-3, mode="vertical")
    s = solve_ivp(lambda t, y: EM.f(t, y), (0, 10 * c.T), c.U[0], method="DOP853", rtol=1e-12, atol=1e-13, t_eval=np.arange(11) * c.T)
    assert np.abs(s.y.T - c.evaluate(c.rho * np.arange(11))).max() < 1e-7
    surface, path, cross = tori.torus_picture(c, U, revolutions=3)
    assert np.abs(path[2, 0] - cross[2, :3]).max() < 1e-10 and surface.shape[1:] == (48, 3)


def test_four_conditions_choose_the_torus():
    """The invariance alone leaves the four parameters named in the text: the matrix of the 6 N equations has rank 6 N − 2, and 6 N + 2 with the conditions."""
    po = _halo()
    c, U, _ = tori.torus_about(po, 5e-3)
    N = c.N
    d = c.U[:, :3] - c.U[:, :3].mean(0)
    _, _, _, J, _, K, _ = tori._pieces(po.model, U, c.T, c.rho, float(np.mean(np.sum(d * d, 1))), po.jacobi)
    s = np.linalg.svd(J, compute_uv=False)
    assert np.sum(s < 1e-6 * s[0]) == 2 and s[6 * N - 3] > 1e3 * s[6 * N - 2]
    D = tori.fourier_ops(N, 0.0)[2]
    phase = np.zeros((2, 6 * N + 2))
    phase[0, :-2], phase[1, :-2] = (D @ c.U).ravel() / N, np.array([EM.f(0, x) for x in c.U]).ravel() / N
    full = np.linalg.svd(np.vstack([J, K, phase]), compute_uv=False)
    assert full[-1] > 1e3 * s[6 * N - 2]


def test_whole_torus_agrees_with_gmos():
    """The invariance equation solved on the whole surface, without a flight, gives the torus of GMOS (Baresi, Olikara and Scheeres 2018)."""
    import numpy as np

    from halo import tori
    from halo import workflows as W
    m = W.cr3bp_model("earth-moon")
    for point, kind, k, km, mode in (("L2", "halo-S", 20, 1000.0, "max"), ("L1", "lyapunov", 2, 1000.0, "vertical")):
        po = W.family("earth-moon", point, kind, 30)[k]
        c, U, _ = tori.torus_about(po, km / m.lstar, mode=mode)
        g, history = tori.surface_about(po, km / m.lstar, mode=mode)
        q, V = g.circles(8)
        assert g.residual < 1e-10 and len(history) <= 5
        assert abs(q.T - c.T) < 1e-7 and abs(q.rho - c.rho) < 1e-7 and abs(q.amplitude - c.amplitude) < 1e-3 * c.amplitude
        assert tori._off_grid(V, q) < 1e-8                                      # flown afterwards, the states stay on the surface
        f, A = tori._rates(m.mu, po.x0[None])
        d = np.array([(np.array(m.f(0.0, po.x0 + 1e-6 * e)) - np.array(m.f(0.0, po.x0 - 1e-6 * e))) / 2e-6 for e in np.eye(6)]).T
        assert np.abs(f[0] - m.f(0.0, po.x0)).max() < 1e-13 and np.abs(A[0] - d).max() < 1e-6


# ------------------------------------------------- the torus of a given frequency, from a chosen point (Henry and Scheeres 2024)
@pytest.fixture(scope="module")
def phased():
    po, theta = _halo(), (np.radians(60.0), np.radians(145.0))
    size = 4000.0 / EM.lstar
    return po, size, theta, tori.phased_about(po, size, theta=theta), tori.torus_about(po, size)


def test_phased_method_finds_the_torus_of_gmos(phased):
    po, size, theta, (c, U, history, info), (g, _, _) = phased
    assert abs(c.T - g.T) < 1e-10 and abs(c.rho - g.rho) < 1e-9
    assert abs(tori.mean_square(info["base"].U) / tori.mean_square(g.U) - 1) < 1e-8
    assert abs(c.jacobi - po.jacobi) < 1e-10
    assert c.residual < 1e-9 and history[-1] < 1e-9
    assert len(info["tried"]) < 9                                   # Newton's method for the frequency


def test_the_phase_map_moves_along_the_torus(phased):
    """Henry and Scheeres, Eq. 22: the identity after a whole turn of either angle, and two shifts add up."""
    _, _, theta, (c, U, _, info), _ = phased
    ref, R = info["reference"], info["reference_curves"]
    for a in ((0.0, 0.0), (2 * np.pi, 0.0), (0.0, 2 * np.pi), (2 * np.pi, 2 * np.pi)):
        assert np.abs(tori.at_phase(ref, R, *a) - R).max() < 1e-9
    once = tori.at_phase(ref, R, 1.3, 0.7)
    twice = tori.at_phase(ref, tori.at_phase(ref, R, 0.4, 1.1), 0.9, -0.4)
    assert np.abs(once - twice).max() < 1e-9
    # flying for the time t adds (w0 t, w1 t) to the angles
    from halo.propagate import propagate_batch
    t = 0.05 * ref.T
    w0, w1 = ref.frequencies()
    assert np.abs(propagate_batch(EM, R[0], 0.0, t).xf - tori.at_phase(ref, R, w0 * t, w1 * t)[0]).max() < 1e-9


def test_the_phase_conditions_choose_the_closest_curve(phased):
    """Eqs. 19 to 23: no turn of the new curve brings it closer to the reference."""
    _, _, theta, (c, U, _, info), _ = phased
    near = tori.at_phase(info["reference"], info["reference_curves"], *theta)[0]
    distance = lambda b: np.sum((c.evaluate(2 * np.pi * np.arange(c.N) / c.N + b) - near)**2) / c.N  # noqa: E731
    d = [distance(b) for b in (-1e-3, 0.0, 1e-3)]
    assert d[1] < d[0] and d[1] < d[2] and abs(d[2] - d[0]) / 2e-3 < 1e-7 * max(1.0, d[1] / 1e-6)
    # the same frequency again gives the reference itself
    same = tori.solve_phased(info["reference"], info["reference_curves"], info["reference"].rho / info["reference"].T, theta=theta, tol=1e-9)
    assert len(same[2]) == 1 and np.abs(same[1][0] - near).max() < 1e-12


def test_the_derivative_with_respect_to_the_frequency(phased):
    """Eqs. 38 to 43 against differences: the error falls with the square of the step."""
    _, _, theta, (c, U, _, info), _ = phased
    ref, R, (dU, dT, drho) = info["reference"], info["reference_curves"], info["rates"]
    w, errors = c.rho / c.T, []
    for h in (2e-4, 1e-4):
        a, b = (tori.solve_phased(ref, R, w + s * h, theta=theta, start=(U, c.T, c.rho), C=c.jacobi) for s in (-1, 1))
        errors.append(np.abs((b[1][0] - a[1][0]) / (2 * h) - dU).max())
        assert abs((b[0].T - a[0].T) / (2 * h) - dT) < 1e-3 * abs(dT) + 1e-4
        assert abs((b[0].rho - a[0].rho) / (2 * h) - drho) < 1e-3 * abs(drho) + 1e-4
    assert 3.0 < errors[0] / errors[1] < 5.0


def test_growing_and_shrinking_directions_are_inverse(phased):
    """The flight keeps the symplectic form, so the two factors of the bundles multiply to 1."""
    c = phased[3][0]
    (ls, _), (lu, _) = tori.hyperbolic_bundle(c, True), tori.hyperbolic_bundle(c, False)
    assert abs(lu) > 1 and abs(ls * lu - 1) < 1e-6


@pytest.mark.parametrize("mode", ["vertical", "planar"])
def test_phased_method_on_a_stable_planar_orbit(mode):
    v = [float(s) for s in CAT["dro-None-None"]["data"][10]]
    po = cr3bp.correct_symmetric(EM, np.array(v[:6]), v[7] / 2, fix="jacobi", jacobi=v[6])
    size = 2500.0 / EM.lstar
    c, *_ = tori.phased_about(po, size, mode=mode, theta=(3.6, 5.0))
    g, *_ = tori.torus_about(po, size, mode=mode)
    assert abs(c.T - g.T) < 1e-9 and abs(c.rho - g.rho) < 1e-9
