"""Offline checks for interactive research tools."""
import numpy as np
import pytest
from halo import cycler_study, encounters, workflows


@pytest.mark.parametrize("key", [*encounters.MISSIONS,"crema"])
def test_reference_tour(key):
    system,phase,rows=encounters.extract(key)
    assert len(rows)>=10 and rows[-1]["leg"]=="end"
    for q in rows:
        assert phase.ets[0] <= q["et"] <= phase.ets[-1]
        if not np.isfinite(q["vinf"]):
            continue
        m=system[q["moon"]]
        rp=m.radius+q["altitude"]
        assert np.hypot(q["BT"],q["BR"]) == pytest.approx(rp*np.sqrt(1+2*m.gm/(rp*q["vinf"]**2)),rel=1e-6)
        assert np.linalg.norm(q["asym_in"])==pytest.approx(q["vinf"])
    assert len(encounters.reachable(system,rows[1],100))>=len(encounters.reachable(system,rows[1],5000))
    if key=="crema":
        assert len(rows)==35
        assert rows[1]["residual"]==pytest.approx(-.743,abs=.001)
        assert np.isnan(rows[0]["period_patched"])


def test_local_continuation():
    for i,(mu,klass,_,_,_) in enumerate(cycler_study.cases):
        seed=cycler_study.printed(i)
        assert seed.klass==klass and seed.stable
        assert np.isfinite(seed.nu_z) and np.isfinite(seed.nu)
        path=workflows.cycler_experiment("track",i,mu*.99999,6)
        assert len(path)>1 and path[-1].defect<1e-8
        assert all(q.klass==klass for q in path)


def test_common_energy():
    families=[workflows.family("earth-moon",name,"lyapunov",n=60) for name in ["L1","L2"]]
    c=(max(f.jacobi.min() for f in families)+min(f.jacobi.max() for f in families))/2
    pair=workflows.match_families(families,c,[f.jacobi_candidates(c)[0] for f in families])
    assert abs(pair[0].jacobi-pair[1].jacobi)<1e-10
    assert all(o.periodicity_error()<1e-6 for o in pair)
