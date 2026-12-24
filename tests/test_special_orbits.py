"""The stored spatial families, the quasi-periodic orbits and the numbers used to compare orbits."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import constants as K
from halo import orbit_metrics, special_orbits as SO

M = SO.model()
PERIODIC = list(SO.periodic_names().values())
TORI = [k for k in SO.load() if k not in PERIODIC]
JPL = json.loads((Path(__file__).parent / "data" / "jpl_special_orbits.json").read_text(encoding="utf-8"))


def rhs(_t, s, mu=float(JPL["mass_ratio"])):
    """The equations of motion written out here, so that the check does not use Halo's."""
    x, y, z, u, v, w = s
    a, b = (1 - mu) / ((x + mu)**2 + y * y + z * z)**1.5, mu / ((x - 1 + mu)**2 + y * y + z * z)**1.5
    return [u, v, w, 2 * v + x - a * (x + mu) - b * (x - 1 + mu), -2 * u + y - (a + b) * y, -(a + b) * z]


def flow(x0, T, **kw):
    return solve_ivp(rhs, (0, T), x0, method="DOP853", rtol=1e-13, atol=1e-13, **kw)


def test_units_are_those_of_the_jpl_catalogue():
    assert M.mu == float(JPL["mass_ratio"]) and M.lstar == JPL["lunit"] and M.tstar == JPL["tunit"]


@pytest.mark.parametrize("key", PERIODIC)
def test_orbits_close_with_another_integrator(key):
    """First, shown and last member with scipy's DOP853: back at the start, clear of both bodies, out of the plane."""
    fam = SO.family(key)
    for i in sorted({0, SO.load()[key]["show"], len(fam) - 1}):
        o = fam[i]
        s = flow(o.x0, o.period, t_eval=np.linspace(0, o.period, 4000))
        grow = max(1.0, float(np.max(np.abs(np.linalg.eigvals(o.monodromy)))))
        assert np.linalg.norm(s.y[:, -1] - o.x0) < 1e-10 * grow + 1e-9, (key, i)
        earth, moon = M.min_altitudes_km(s.y.T)
        assert earth > 100 and moon > 20, (key, i)
        # a family can start or end on a planar one; the member shown first is well out of the plane
        assert np.abs(s.y[2]).max() > (0.02 if i == SO.load()[key]["show"] else 1e-5), (key, i)


@pytest.mark.parametrize("key", PERIODIC)
def test_member_between_two_stored_ones(key):
    fam, i = SO.family(key), SO.load()[key]["show"]
    j = i + 1 if i + 1 < len(fam) else i - 1
    C = 0.5 * (fam.jacobi[i] + fam.jacobi[j])
    o = fam.at_jacobi(C)
    assert abs(o.jacobi - C) < 1e-10
    lo, hi = sorted((fam.period[i], fam.period[j]))
    assert lo - 1e-2 < o.period < hi + 1e-2


@pytest.mark.parametrize("key", list(JPL["families"]))
def test_against_the_jpl_catalogue(key):
    """The member of Halo's family at the published Jacobi constant has the published period, stability and size."""
    fam = SO.family(key)
    for row in JPL["families"][key]["rows"]:
        x0, C, T, nu = np.array(row[:6]), row[6], row[7], row[8]
        o = fam.at_jacobi(C)
        assert abs(o.period - T) < 1e-8 and abs(o.stability - nu) < 1e-6 * nu + 1e-6
        t = np.linspace(0, T, 6000)
        theirs, mine = flow(x0, T, t_eval=t).y[:3].T, o.states(6000).x[:, :3]
        moon = np.array([1 - M.mu, 0, 0])
        for q in (lambda X: np.linalg.norm(X - moon, axis=1).max(), lambda X: np.abs(X[:, 2]).max()):
            assert abs(q(theirs) - q(mine)) < 2e-6


@pytest.mark.parametrize("key", TORI)
def test_quasi_periodic_orbits_stay_on_their_torus(key):
    """One turn maps the stored circle onto itself, turned by rho: checked with scipy at angles between the stored ones."""
    q = SO.load()[key]["members"][SO.load()[key]["show"]]
    U, T, rho = np.array(q["U"]), q["T"], q["rho"]
    N = len(U)
    k = np.fft.fftfreq(N, 1.0 / N)
    c = np.fft.fft(U, axis=0) / N
    at = lambda th: np.real(np.exp(1j * th * k) @ c)  # noqa: E731
    for th in (0.05, 1.7, 3.3, 5.1):
        miss = flow(at(th), T).y[:3, -1] - at(th + rho)[:3]
        assert np.linalg.norm(miss) * M.lstar < 0.05, key          # km, after a flight of two weeks


def test_orbit_gives_what_the_page_shows():
    r = SO.orbit("butterfly")
    assert r["closure_km"] < 1.0 and r["jacobi_drift"] < 1e-9 and not r["quasi_periodic"]
    C, days = SO.family_curve("butterfly")
    assert len(C) == r["n_members"] and abs(days[r["member"]] - r["period_days"]) < 1e-9
    assert SO.orbit("lissajous2")["quasi_periodic"]
    with pytest.raises(ValueError, match="quasi-periodic"):
        SO.family("lissajous2")


# ------------------------------------------------------------------ numbers for the comparison
def test_pole_visibility_and_mirror_image():
    """Counted again point by point; the mirror image of an orbit in the plane z = 0 swaps the two poles."""
    from halo.cr3bp import mirror_z
    o = SO.family("butterfly")[SO.load()["butterfly"]["show"]]
    a, b = orbit_metrics.metrics(o), orbit_metrics.metrics(mirror_z(o))
    assert abs(a["north_pole_percent"] - b["south_pole_percent"]) < 0.1
    R, n, up = K.RADIUS["MOON"] / M.lstar, 3000, 0
    s = flow(o.x0, o.period, t_eval=np.arange(n) * o.period / n)
    for p in s.y[:3].T:
        r = p - np.array([1 - M.mu, 0.0, R])
        up += np.arctan2(r[2], np.hypot(r[0], r[1])) >= np.radians(10.0)
    assert abs(a["north_pole_percent"] - 100.0 * up / n) < 0.2


def test_doubling_time_is_the_growth_of_a_small_deviation():
    o = SO.family("dragonfly")[SO.load()["dragonfly"]["show"]]
    lam, V = np.linalg.eig(o.monodromy)
    v = np.real(V[:, np.argmax(np.abs(lam))])
    v *= 1e-7 / np.linalg.norm(v)
    end = [flow(o.x0 + s * v, o.period).y[:, -1] for s in (1, -1)]
    grown = np.linalg.norm(end[0] - end[1]) / 2e-7
    m = orbit_metrics.metrics(o)
    assert abs(np.log2(grown) - m["period_days"] / m["doubling_days"]) < 1e-3


def test_moon_hides_the_earth_only_behind_it():
    """A distant retrograde orbit in the plane passes behind the Moon; its hidden share follows from the angles alone."""
    from halo import cr3bp
    o = cr3bp.continue_family(M, cr3bp.dro_seed(M), n=8)[4]
    s = flow(o.x0, o.period, t_eval=np.linspace(0, o.period, 6001)[:-1]).y[:3].T
    earth, moon, R = np.array([-M.mu, 0, 0]), np.array([1 - M.mu, 0, 0]), K.RADIUS["MOON"] / M.lstar
    hidden = 0
    for p in s:
        a, b = moon - p, earth - p
        off = np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
        hidden += off < np.arcsin(R / np.linalg.norm(a)) and np.linalg.norm(a) < np.linalg.norm(b)
    assert 0 < hidden and abs(orbit_metrics.metrics(o)["primary_visible_percent"] - 100 * (1 - hidden / len(s))) < 0.1
