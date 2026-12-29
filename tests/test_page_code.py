"""The script "whole page" of the Code window repeats every computation of a page; here it runs on its own."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")
from test_code_export import _periodic  # noqa: E402


def _halo(w):
    _periodic("earth-moon", "L2", "halo-S", 0.4)(w)
    p = w.page["CR3BPPage"]
    p.to_ephemeris()
    p.compute_manifolds()
    return p, ("W.family(", "W.ephemeris_orbit(", "W.manifold_tubes(", "zero_velocity_surface")


def _cycler(w):
    p = w.page["CyclersPage"]
    w.show_page(p)
    p.system.setCurrentIndex(0)
    p.kind.setCurrentIndex(0)
    p.compute()
    p.table.selectRow(max(range(len(p.hits)), key=lambda k: abs(p.hits[k]["sym"].nu)))
    p.to_ephemeris()
    p.player.mode.setCurrentIndex(2)
    assert p.player.flow is not None and p.player.mode.currentIndex() == 2
    return p, ("W.cyclers_job(", "W.cycler_ephemeris_job(", "W.manifold_tubes(")


def _primary(name, *jobs):
    def go(w):
        p = w.page[name]
        w.show_page(p)
        if name == "CorrectionPage":
            p.suggest()
            p.compute()
        elif name != "LaunchVehiclePage":
            w.run_primary()
        return p, jobs
    return go


PAGES = {"halo": _halo, "cycler": _cycler, "transfer": _primary("TransferPage", "W.design_mga("),
         "connections": _primary("ConnectionsPage", "W.connections_search("), "poincare": _primary("PoincarePage", "W.poincare_map_job("),
         "reach": _primary("OrbitTransferPage", "W.orbit_transfer_job("), "orbit": _primary("OrbitBasicsPage", "O.ground_track"),
         "correction": _primary("CorrectionPage", "pseudo_arclength"), "rockets": _primary("LaunchVehiclePage", "lw.compute_launch_windows"),
         "fidelity": _primary("ModelFidelityPage", "W.fidelity_compare_job(")}


@pytest.mark.parametrize("name", PAGES)
def test_the_script_of_the_page_runs(window, tmp_path, name):
    from halo.gui.code_export import code_for
    p, parts = PAGES[name](window)
    text = code_for(p).page
    for q in parts:
        assert q in text, (q, text[:600])
    f = tmp_path / "page.py"
    f.write_text(text, encoding="utf-8")
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, encoding="utf-8", timeout=300, cwd=tmp_path,
                       env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr[-1500:]
