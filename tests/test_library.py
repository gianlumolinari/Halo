"""The library without the desktop app: every module and a computation of each kind, with the packages of the app blocked."""
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "halo"
BLOCK = '''
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("PySide6", "pyqtgraph", "OpenGL", "PIL", "matplotlib", "contourpy") or name.startswith("halo.gui"):
            raise ImportError(name + " belongs to the desktop app")
sys.meta_path.insert(0, Block())
'''


def _run(code):
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", BLOCK + code], capture_output=True, text=True, encoding="utf-8", timeout=240)
    assert r.returncode == 0, r.stderr[-1500:]
    return r.stdout


def test_every_module_can_be_imported_without_the_app():
    names = sorted(f.stem for f in SRC.glob("*.py") if f.stem not in ("__init__", "__main__"))
    assert len(names) > 40
    _run("import importlib\n" + "\n".join(f"importlib.import_module('halo.{n}')" for n in names))


def test_tasks_of_the_pages_run_without_the_app():
    out = _run('''
import numpy as np
from halo import rotations, route, spice, workflows as W
from halo.orbit_metrics import metrics
quiet = dict(progress=lambda s: None)
fam = W.family("earth-moon", "L2", "halo-S", n=15, **quiet)
print("orbit", metrics(fam[5])["period_days"] > 10)
t = spice.et_to_mjd2000(spice.utc2et(["2028-10-01", "2029-01-31"]))
r = W.design_mga(W.MGASpec("EARTH", [], "MARS", launch=(float(t[0]), float(t[1])), tof=[(180, 360)], encoding="mga", arrival="flyby",
                           gens=40, restarts=1), W.BodySet(), **quiet)
print("transfer", len(r["solutions"]) > 0)
print("body", route.to_body("europa") is not None)
print("rotation", np.allclose(rotations.Sequence.of("313", ["a", "b", "c"]).matrix([0, 0, 0]), np.eye(3)))
''')
    assert out.split() == ["orbit", "True", "transfer", "True", "body", "True", "rotation", "True"]


def test_sessions_saved_before_the_move_still_find_their_classes():
    from halo import safe_io, workflows
    for name in ("Target", "BodySet", "MGASpec"):
        for old in (f"mdapp.gui.services.{name}", f"halo.gui.services.{name}", f"halo.workflows.{name}"):
            assert safe_io._resolve_dc(old) is getattr(workflows, name)


def test_the_app_says_what_it_needs_when_qt_is_missing():
    code = BLOCK.replace(' or name.startswith("halo.gui")', "") .replace("raise ImportError(name + \" belongs to the desktop app\")", "return None")
    code += """
import importlib.util as u
real = u.find_spec
u.find_spec = lambda n, *a: None if n in ("PySide6", "pyqtgraph") else real(n, *a)
from halo.gui.__main__ import main
sys.exit(main())
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "needs PySide6, pyqtgraph" in r.stderr and "Traceback" not in r.stderr


def test_missing_ephemeris_files_are_named_with_the_command_that_gets_them(tmp_path):
    r = subprocess.run([sys.executable, "-c", "from halo import spice; spice.utc2et('2030-01-01')"], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "HALO_KERNELS": str(tmp_path), "HALO_AUTO_FETCH_KERNELS": "0"})
    last = r.stderr.strip().splitlines()[-1]
    assert r.returncode and last.startswith("FileNotFoundError") and "de440s.bsp" in last and "halo kernels fetch" in last
