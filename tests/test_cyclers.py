"""Earth-Moon cycler trajectories (JPL catalogue resonant families).

Every test touches the JPL periodic_orbits API, so they are marked
``network``; they are cached by ``requests_cache`` after the first run.
"""
import pytest

from halo.models import CR3BP
from halo import cyclers

pytestmark = pytest.mark.network


def test_cycler_family_3_1():
    m = CR3BP.system("earth-moon")
    fam = cyclers.cycler_family(m, 3, 1, every=200)
    assert len(fam.orbits) > 10
    # 3:1 resonance: inertial spacecraft period is 1/3 lunar; rotating-frame
    # period is one sidereal lunar period (~27.3 days) ≈ 2π TU.
    po = fam.orbits[0]
    T_days = po.period * m.tstar / 86400.0
    assert 27.0 < T_days < 28.5
    # The catalogue state is a fixed point of our propagator: periodicity_error < 1 km.
    assert po.periodicity_error() * m.lstar < 1.0


def test_characterise_finds_perigees_and_perilunes():
    m = CR3BP.system("earth-moon")
    fam = cyclers.cycler_family(m, 3, 1, every=100)
    po = fam.orbits[10]
    c = cyclers.characterise(po, n_samples=3000)
    assert c["perigees"], "expected at least one Earth periapsis per period"
    assert c["perilunes"], "expected at least one lunar periapsis per period"
    # 3:1 cycler should have 3 Earth periapses per lunar period.
    assert 2 <= len(c["perigees"]) <= 4
    # Altitudes are positive (orbit not inside the Earth).
    assert c["lowest_perigee_km"] > 0.0
    assert c["lowest_perilune_km"] > 0.0


def test_families_search_finds_halos_near_the_moon():
    """halo.families.search over the local halo-N family at L1 recovers
    members with a low perilune under a 15,000 km requirement."""
    from halo import families
    m = CR3BP.system("earth-moon")
    req = families.OrbitRequirements(
        period_days=(5.0, 12.0),
        secondary_peri_alt_km=(2000.0, 15000.0),
        kinds=("halo-N",),
        points=("L1",),
        max_stability=1e4,
    )
    hits = families.search(m, req, n_local=60, limit=5)
    assert hits, "no halos passed the filter"
    for h in hits:
        assert 2000.0 <= h["secondary_peri_alt_km"] <= 15000.0
        assert 5.0 <= h["period_days"] <= 12.0


def test_search_finds_a_ballistic_cycler():
    """With generous requirements, the 3:1 branch provides low-perigee
    lunar-flyby cyclers that match a reasonable "ballistic cycler" brief."""
    m = CR3BP.system("earth-moon")
    req = cyclers.CyclerRequirements(
        perigee_alt_km=(100.0, 100000.0),
        perilune_alt_km=(100.0, 50000.0),
        period_days=(20.0, 120.0),
    )
    found = cyclers.search(m, req, resonances=[(3, 1)], every=100, limit=5)
    assert found, "no cyclers passed the filter"
    best = found[0]
    assert 100.0 <= best["lowest_perigee_km"] <= 100000.0
    assert 100.0 <= best["lowest_perilune_km"] <= 50000.0
    assert best["period_days"] > 20.0
