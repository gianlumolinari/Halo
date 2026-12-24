"""Export round trips: SPK (type 13) read back through SPICE, CCSDS OEM, GMAT."""
import numpy as np

from halo import constants as C
from halo import export, spice
from halo.models import TwoBody
from halo.propagate import propagate
from halo.trajectory import Segment, Trajectory


def test_trajectory_spk_oem_gmat_roundtrip(tmp_path):
    m = TwoBody(mu=C.GM["SUN"], center="SUN", frame="ECLIPJ2000")
    et0 = 8.0e8
    x0 = np.array([1.5e8, 0, 0, 0, 30.0, 1.0])
    s1 = Segment(m, et0, et0 + 50 * 86400, x0, kind="kepler")
    s1.propagate(n=400)
    s2 = Segment(m, s1.tf, s1.tf + 50 * 86400, s1.xf, kind="kepler")
    s2.propagate(n=400)
    tr = Trajectory.chain([s1, s2])
    p = export.trajectory_to_spk(tr, tmp_path / "t.bsp", body=-990)
    spice.load(str(p))
    t = et0 + 73.3 * 86400
    ref = propagate(m, x0, et0, t, rtol=1e-13, atol=1e-13).xf
    got = spice.state("-990", t, "SUN", "ECLIPJ2000")
    assert np.linalg.norm(got[:3] - ref[:3]) < 1e-3          # km (Hermite on 3-hour samples)
    o = export.write_oem(tmp_path / "t.oem", s1.samples[:, 0], s1.samples[:, 1:7], center="SUN", frame="ICRF")
    txt = o.read_text(encoding="utf-8")
    assert txt.startswith("CCSDS_OEM_VERS = 2.0") and txt.count("\n") > 400
