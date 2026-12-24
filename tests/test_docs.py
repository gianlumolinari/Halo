"""The Python examples of the README and of the library guide run as printed, and links between the documents exist."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCKS = [(f"{f.name}-{k}", b) for f in DOCS for k, b in enumerate(re.findall(r"```python\n(.*?)```", f.read_text(encoding="utf-8"), re.S))]


@pytest.mark.parametrize("name,code", BLOCKS, ids=[n for n, _ in BLOCKS])
def test_example_runs(name, code, tmp_path):
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=240, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout.strip(), "prints nothing"


@pytest.mark.parametrize("doc", DOCS, ids=lambda f: f.name)
def test_links_exist(doc):
    for target in re.findall(r"\]\((?!https?:|#|mailto:)([^)#]+)", doc.read_text(encoding="utf-8")):
        assert (doc.parent / target).exists(), target


def test_validation_page_lists_every_check():
    from halo import checks
    text = (ROOT / "docs" / "validation.md").read_text(encoding="utf-8")
    for c in checks.CHECKS.values():
        assert c.title in text and c.source in text and c.what in text, f"{c.key}: run tools/make_validation_page.py"


@pytest.mark.parametrize("name", ["cr3bp_connections", "moon_tour_jupiter", "torus_connection"])
def test_example_script_runs_in_an_empty_folder(name, tmp_path):
    pytest.importorskip("matplotlib")
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "examples" / f"{name}.py")], capture_output=True, text=True, encoding="utf-8",
                       timeout=240, cwd=tmp_path, env={**os.environ, "MPLBACKEND": "Agg"})
    assert r.returncode == 0, r.stderr[-1500:]
    assert list(tmp_path.glob("*.png")), "no figure"


def test_examples_and_notebooks_do_not_write_in_the_repository():
    for f in [*(ROOT / "examples").glob("*.py"), *(ROOT / "notebooks").glob("*.ipynb")]:
        assert not re.search(r"docs[/\\\" ,]+figures", f.read_text(encoding="utf-8")), f.name
