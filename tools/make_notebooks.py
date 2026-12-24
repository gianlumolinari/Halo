"""Build executed notebooks in notebooks/ from the scripts in examples/.

Each script becomes: a markdown cell from its docstring, then code cells split
at blank-line-separated top-level blocks. Run from the project root."""
import ast
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

root = Path(__file__).resolve().parents[1]
out = root / "notebooks"
out.mkdir(exist_ok=True)
for script in sorted((root / "examples").glob("*.py")):
    src = script.read_text()
    doc = ast.get_docstring(ast.parse(src)) or script.stem
    body = src.split('"""', 2)[2].strip()
    body = body.replace('Path(__file__).resolve().parents[1] / "docs" / "figures"', 'Path("../docs/figures")')
    blocks, cur = [], []
    for line in body.splitlines():
        if not line.strip() and cur and not line.startswith(" "):
            blocks.append("\n".join(cur))
            cur = []
        else:
            cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(f"# {script.stem.replace('_', ' ')}\n\n{doc}")]
    nb.cells += [nbformat.v4.new_code_cell("%matplotlib inline")] + [nbformat.v4.new_code_cell(b) for b in blocks if b.strip()]
    if "--no-exec" not in sys.argv:
        ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(out)}})
    nbformat.write(nb, out / f"{script.stem}.ipynb")
    print("wrote", script.stem)
