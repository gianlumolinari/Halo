"""Every published number shown under Checks, computed again."""
import pytest

from halo import checks


@pytest.mark.parametrize("key", list(checks.CHECKS))
def test_published_numbers(key):
    rows = checks.run(key)
    assert rows and all(r.tol is not None for r in rows)
    bad = [f"{r.quantity}: published {r.published}, Halo {r.halo:.6g}, allowed {r.tol}" for r in rows if not r.ok and not r.known]
    assert not bad, "\n".join(bad)
    assert not [r.quantity for r in rows if r.known and r.ok], "agrees now: the text and `known` are out of date"


def test_differences_larger_than_allowed_are_few_and_written_down():
    """`known` is for differences that the text names, not a way to pass."""
    import inspect
    assert "known=" not in inspect.getsource(checks).split("@check(", 1)[1]


def test_the_misprint_in_the_table_of_gomez_is_the_only_value_left_out():
    """Tr2 of the first orbit: the digits of the book with the decimal point moved."""
    second = [checks.gomez_bifurcation(line)[1] for line in checks.GOMEZ_LINES]
    assert abs(second[0] / 10 - -0.10094872644) < 1e-8
    assert [line[5] is None for line in checks.GOMEZ_LINES] == [True, False, False, False]


def test_stability_of_the_halo_orbit_closest_to_the_moon_against_40_digits():
    """Orbit 17 about L2, Table 2.16 of Gómez et al., with a Taylor series in mpmath: P = 1.7118308988807, Q = 0.34907420920713."""
    from halo.cr3bp import correct_symmetric
    from halo.models import CR3BP
    mu, lines = checks.GOMEZ_FAMILIES["Earth–Moon"]
    left_out = [line for line in lines if line[6] is None]
    assert [line[0] for line in left_out] == ["L2, orbit 17"] and all(q is not None for *_, q in checks.GOMEZ_FAMILIES["Sun–(Earth+Moon)"][1])
    _name, x, z, vy, h, _p, _q = left_out[0]
    P, Q = checks.stability_parameters(correct_symmetric(CR3BP(mu=mu, lstar=1.0, tstar=1.0), [-x, 0, z, 0, -vy, 0.0], h, fix="x").monodromy)
    assert abs(P - 1.7118308988807) < 1e-5 and abs(Q - 0.34907420920713) < 1e-5


def test_hill_orbits_against_scipy():
    """The orbits of the check with an entry that is not compared: period and spatial rotation angle by scipy from the printed state."""
    from halo.cr3bp import correct_symmetric
    from halo.models import Hill
    from scipy.integrate import solve_ivp

    def hill(_t, s):
        x, y, u, v, a, b = s
        r3 = (x * x + y * y) ** 1.5
        return [u, v, 2 * v + 3 * x - x / r3, -2 * u - y / r3, b, -a - a / r3]

    left_out = [line for line in checks.AYDIN_LINES if line[4] is None or line[6] is None]
    assert [line[2] for line in left_out] == [0.31084341, 0.65507201, 1.02352062, 1.19987901]
    for (_fam, _G, x, vy, *_rest), T in zip(left_out, (2.94540, 2.50420, 4.04267, 4.59864)):
        o = correct_symmetric(Hill(), [x, 0, 0, 0, vy, 0.0], T / 2, fix="x", tol=1e-11)
        assert abs(o.period - T) < 2e-5
        a, b = (solve_ivp(hill, (0, o.period), [x, 0, 0, o.x0[4], *start], method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1] for start in ((1, 0), (0, 1)))
        assert abs(a[0] - x) < 1e-6 and abs(a[1]) < 1e-6
        assert abs(a[4] + b[5] - o.monodromy[2, 2] - o.monodromy[5, 5]) < 1e-6


def test_each_check_names_its_source_and_page():
    pytest.importorskip("PySide6")
    from halo.gui.registry import page_classes
    names = {c.__name__ for _g, cs in page_classes() for c in cs}
    for c in checks.CHECKS.values():
        assert c.page in names and len(c.source) > 40 and len(c.what) > 40
