"""The stored families, the quasi-periodic orbits and the numbers used to compare orbits."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from halo import constants as K
from halo import orbit_metrics, special_orbits as SO

M = SO.model()
PERIODIC = SO.names(periodic=True)
PLANAR = {"short4", "long4", "short5", "long5", "dpo", "lpo_east", "lpo_west"}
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
    """First, shown and last member with scipy's DOP853: back at the start, clear of both bodies, in the plane or out of it."""
    fam = SO.family(key)
    for i in sorted({0, SO.load()[key]["show"], len(fam) - 1}):
        o = fam[i]
        s = flow(o.x0, o.period, t_eval=np.linspace(0, o.period, 4000))
        grow = max(1.0, float(np.max(np.abs(np.linalg.eigvals(o.monodromy)))))
        earth, moon = M.min_altitudes_km(s.y.T)
        low = 30 if moon < 300 else 1                         # a low pass over the Moon enlarges the differences of the integrators
        assert np.linalg.norm(s.y[:, -1] - o.x0) < low * (1e-10 * grow + 1e-9), (key, i)
        assert earth > 100 and moon > 20, (key, i)
        # a family can start or end on a planar one; the member shown first is well out of the plane
        z = np.abs(s.y[2]).max()
        assert z < 1e-9 if key in PLANAR else z > (0.02 if i == SO.load()[key]["show"] else 1e-5), (key, i)


@pytest.mark.parametrize("key", PERIODIC)
def test_member_between_two_stored_ones(key):
    fam, i = SO.family(key), SO.load()[key]["show"]
    j = i + 1 if i + 1 < len(fam) else i - 1
    C = 0.5 * (fam.jacobi[i] + fam.jacobi[j])
    o = fam.at_jacobi(C, seed_index=i)
    assert abs(o.jacobi - C) < 1e-10
    lo, hi = sorted((fam.period[i], fam.period[j]))
    assert lo - 1e-2 < o.period < hi + 1e-2


def test_member_at_a_jacobi_constant_stays_in_the_family():
    """Where the orbits change fast with C, the correction from the nearest member alone fails or ends on another family."""
    for key, i in (("dpo", 7), ("lpo_west", 0), ("lpo_west", 5), ("p2ho2", 22), ("p6dro", 0), ("axial3", 22), ("axial4", 24)):
        fam = SO.family(key)
        C = 0.5 * (fam.jacobi[i] + fam.jacobi[i + 1])
        o = fam.at_jacobi(C, seed_index=i)
        lo, hi = sorted(fam.period[i:i + 2])
        assert abs(o.jacobi - C) < 1e-9 and lo - 1e-2 < o.period < hi + 1e-2, (key, i)


@pytest.mark.parametrize("key", list(JPL["families"]))
def test_against_the_jpl_catalogue(key):
    """The member of Halo's family at the published Jacobi constant has the published period, stability and size."""
    fam = SO.family(key)
    for row in JPL["families"][key]["rows"]:
        x0, C, T, nu = np.array(row[:6]), row[6], row[7], row[8]
        between = (fam.jacobi[:-1] - C) * (fam.jacobi[1:] - C) <= 0                 # C can belong to two members: the one with this period
        off = np.abs(fam.period[:-1] + (C - fam.jacobi[:-1]) * np.diff(fam.period) / np.diff(fam.jacobi) - T)
        o = fam.at_jacobi(C, seed_index=int(np.argmin(np.where(between, off, np.inf))) if between.any() else None)
        # a start low over the Moon makes the entries of the monodromy matrix large, and the index loses digits with them
        assert abs(o.period - T) < 1e-8 and abs(o.stability - nu) < 1e-6 * nu + 1e-6 + 1e-9 * np.linalg.norm(o.monodromy, 2)
        t = np.linspace(0, T, 6000)
        theirs, mine = flow(x0, T, t_eval=t).y[:3].T, o.states(6000).x[:, :3]
        moon = np.array([1 - M.mu, 0, 0])
        for q in (lambda X: np.linalg.norm(X - moon, axis=1).max(), lambda X: np.abs(X[:, 2]).max()):
            assert abs(q(theirs) - q(mine)) < 2e-6


def test_every_family_belongs_to_one_point():
    """The selector offers only the families about the selected point, each of them under one point."""
    from halo import workflows as S
    places = S.family_places("earth-moon")
    assert places == ["L1", "L2", "L3", "L4", "L5", "Moon"] and S.family_places("jupiter-europa") == ["L1", "L2", "L3", "Europa"]
    choices = {p: S.family_choices("earth-moon", p) for p in places}
    stored = [k for p in places for k in choices[p] if k in SO.load()]
    assert sorted(stored) == sorted(PERIODIC)
    assert set(choices["L4"]) == {"short4", "long4", "vertical4", "axial4"} and "axial4" not in choices["L1"]
    assert set(choices["L1"]) == {"lyapunov", "halo-N", "halo-S", "vertical", "axial1"}
    for p in places:
        assert len(set(choices[p].values())) == len(choices[p])
    for system in ("sun-earth", "jupiter-europa"):
        assert set(S.family_choices(system, "L2")) == {"lyapunov", "halo-N", "halo-S", "vertical"}


def _parent(origin):
    """Member of the original family from its Jacobi constant and period, computed again."""
    from halo import cr3bp
    C, T = origin["C"], origin["T"]
    if origin["family"] == "halo":
        fam = cr3bp.halo_family(M, origin["point"], branch="N", n=150)
    elif origin["family"] == "dro":
        fam = cr3bp.continue_family(M, cr3bp.dro_seed(M), n=60)
    else:
        fam = cr3bp.continue_family(M, cr3bp.vertical_seed(M, origin["point"]), n=150)
    return fam.at_jacobi(C, seed_index=int(np.argmin(np.hypot(fam.jacobi - C, fam.period - T))))


@pytest.mark.parametrize("key", [k for k, e in SO.load().items() if e.get("origin")])
def test_the_name_states_the_family_it_branches_from(key):
    """At the stored origin an index of the original orbit is cos(2 pi/q), and the branch has q times the period there."""
    o, fam = SO.load()[key]["origin"], SO.family(key)
    q, p = o["multiple"], _parent(o)
    assert abs(p.period - o["T"]) < 1e-3
    assert min(abs(np.real(nu) - np.cos(2 * np.pi / q)) for nu in p.stability_indices()) < 2e-3
    near = int(np.argmin(np.abs(fam.period - q * o["T"]) + np.abs(fam.jacobi - o["C"])))
    assert min(near, len(fam) - 1 - near) < 4 and abs(fam.period[near] - q * o["T"]) < 0.02 * q * o["T"] and abs(fam.jacobi[near] - o["C"]) < 0.02
    if "(P" in SO.load()[key]["name"]:
        assert f"(P{q}" in SO.load()[key]["name"]


def test_period_doublings_are_numbered_by_the_perilune_radius():
    r = [_parent(SO.load()[k]["origin"]).min_altitudes_km()[1] for k in ("butterfly", "p2ho2")]
    s = [_parent(SO.load()[k]["origin"]).min_altitudes_km()[1] for k in ("p4ho1", "p4ho2")]
    assert r[0] < r[1] and s[0] < s[1]


@pytest.mark.parametrize("key", ["short", "long", "vertical", "axial"])
def test_families_of_l5_are_the_mirror_images_of_those_of_l4(key):
    a, b = SO.family(key + "4"), SO.family(key + "5")
    i = SO.load()[key + "4"]["show"]
    assert np.allclose(a[i].x0 * [1, -1, 1, -1, 1, -1], b[i].x0, atol=1e-9) and abs(a[i].stability - b[i].stability) < 1e-6 * a[i].stability
    assert SO.load()[key + "5"]["point"] == "L5" and "L4" not in SO.load()[key + "5"]["note"]


def test_keys_of_an_earlier_version():
    assert SO.orbit("cage6")["key"] == "p6dro"
    with pytest.raises(KeyError, match="There is no family"):
        SO.orbit("crown")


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
