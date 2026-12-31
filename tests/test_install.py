"""The installer for macOS and the parts of the build it relies on."""
import re
import ssl
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAC = (ROOT / "install_macos.sh").read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="needs bash")
def test_the_script_is_valid_and_runs_only_when_it_is_complete():
    assert subprocess.run(["bash", "-n", str(ROOT / "install_macos.sh")]).returncode == 0
    code = [q for q in MAC.splitlines() if q and not q.startswith("#")]
    assert code[-1] == 'main "$@"'                             # a download that breaks off defines functions, and starts nothing


def test_it_installs_the_packages_of_the_application():
    toml = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    gui = set(re.findall(r'"([^"]+)"', re.search(r"^gui = \[(.*)\]", toml, re.M).group(1)))
    mac = set(re.findall(r'"([^"]+)"', re.search(r"^PACKAGES=\((.*)\)", MAC, re.M).group(1)))
    assert mac == {q.replace("PySide6>", "PySide6-Essentials>") for q in gui}


def test_only_modules_of_qt_that_it_installs_are_used():
    essentials = {"QtCore", "QtGui", "QtWidgets", "QtSvg", "QtOpenGL", "QtOpenGLWidgets"}
    used = set()
    for p in (ROOT / "src" / "halo").rglob("*.py"):
        for q in re.findall(r"from PySide6 import ([^\n#]+)", p.read_text(encoding="utf-8")):
            used |= {w.strip().split(" as ")[0] for w in q.split(",")}
    assert used and used <= essentials


def test_the_guides_name_the_same_command():
    line = "curl -fsSL https://raw.githubusercontent.com/gianlumolinari/Halo/main/install_macos.sh | bash"
    for p in ("README.md", "docs/INSTALL_GUIDE.md", "docs/index.html", "install_macos.sh"):
        assert line in (ROOT / p).read_text(encoding="utf-8"), p


def test_the_folders_of_numpy_are_relative_only_inside_the_source(tmp_path):
    code = re.search(r"in_tree = '''(.*?)'''", (ROOT / "meson.build").read_text(encoding="utf-8")).group(1)
    assert "\n" not in code and '"' not in code                 # it is passed on a command line, on Windows too

    def where(cwd):
        return subprocess.run([sys.executable, "-c", code, "numpy"], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    import numpy as np
    inside = Path(np.__file__).resolve().parents[1]
    assert where(tmp_path) == np.get_include()
    assert not Path(where(inside)).is_absolute() and (inside / where(inside)).resolve() == Path(np.get_include()).resolve()


def test_downloads_trust_the_system_and_certifi():
    import certifi

    from halo import net
    alone = ssl.create_default_context(cafile=certifi.where())
    both = {q["serialNumber"] for q in net.certificates().get_ca_certs()}
    assert {q["serialNumber"] for q in alone.get_ca_certs()} <= both
    assert net.certificates().verify_mode == ssl.CERT_REQUIRED
