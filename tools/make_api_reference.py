"""Write docs/api/reference.md: every public class and function of the library, from the source code.

    python tools/make_api_reference.py            # write the file
    python tools/make_api_reference.py --check    # only compare it with the source
"""
import ast
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "api" / "reference.md"
# chapter of the guide (0: none) -> modules
SUBJECTS = [
    ("Models", "01-models.md", "models gravity fidelity ephemeris_system"),
    ("Propagation", "02-propagation.md", "propagate steppers integrators kepler_stm analysis"),
    ("Periodic orbits", "03-periodic-orbits.md", "cr3bp cr3bp_advanced discovery families special_orbits poincare solvers shooting station_keeping cyclers "
     "cycler_study orbit_metrics own_trajectory model_change"),
    ("Invariant manifolds", "04-manifolds.md", "manifold_links manifold_steps oterma"),
    ("Tori", "05-tori.md", "tori"),
    ("Interplanetary flight", "06-interplanetary.md", "mga star flyby_steps optimise smallbody gtop"),
    ("Moon tours", "07-moon-tours.md", "tours endgame tours3b tours_eph"),
    ("Low thrust", "08-low-thrust.md", "lowthrust"),
    ("Orbits about a body", "09-orbits-about-a-body.md", "orbit elements coverage proximity"),
    ("Frames and time", "10-frames-and-time.md", "rotations synodic spice earth time jpl"),
    ("Transfers", "11-transfers.md", "orbit_transfer moon_transfer departure burn_search refine cislunar launch_window launch_vehicles route"),
    ("Data, files and checks", "", "bodies constants trajectory mission missions mission_kernels encounters atlas_data esa_models export gmat checks papers "
     "cache safe_io net cli"),
    ("Whole tasks", "", "workflows"),
]


def plain(text):
    """The first paragraph of a docstring as Markdown text."""
    text = " ".join(inspect.cleandoc(text or "").split("\n\n")[0].split())
    parts = re.split(r"(``.+?``|`[^`]+`)", text)
    return "".join(p if p.startswith("`") else re.sub(r"([\\*_<>$|\[\]~])", r"\\\1", p) for p in parts)


def signature(node):
    a = ast.unparse(node.args)
    return re.sub(r"^(self|cls)(, )?", "", a)


def functions(body):
    return [n for n in body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]


def kind(node):
    names = [ast.unparse(d) for d in node.decorator_list]
    return "property" if any(n in ("property", "cached_property", "functools.cached_property") for n in names) else ""


def module(name):
    path = ROOT / "src" / "halo" / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = [f"### `halo.{name}`", "", f"{plain(ast.get_docstring(tree))} [Source](../../src/halo/{name}.py)", ""]
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and not n.name.startswith("_"):
            d = plain(ast.get_docstring(n))
            out.append(f"- `{n.name}({signature(n)})`" + (f": {d}" if d else ""))
        elif isinstance(n, ast.ClassDef) and not n.name.startswith("_"):
            d = plain(ast.get_docstring(n))
            fields = [b.target.id for b in n.body if isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name) and not b.target.id.startswith("_")]
            out.append(f"- class `{n.name}`" + (f": {d}" if d else "") + (f" Fields: {', '.join(f'`{f}`' for f in fields)}." if fields else ""))
            for m in functions(n.body):
                d = plain(ast.get_docstring(m))
                head = f"`{m.name}`" if kind(m) else f"`{m.name}({signature(m)})`"
                out.append(f"  - {head}" + (f": {d}" if d else ""))
    return out + [""]


def build():
    known = {m for *_, ms in SUBJECTS for m in ms.split()}
    there = {p.stem for p in (ROOT / "src" / "halo").glob("*.py")} - {"__init__"}
    if known != there:
        raise SystemExit(f"modules without a subject: {sorted(there - known)}; subjects without a module: {sorted(known - there)}")
    out = ["# Reference", "", "Every public class and function of the library with its arguments and the first lines of its description. This page is written from the "
           "source code by `tools/make_api_reference.py`. The theory is in the [chapters of the guide](README.md).", "", "**Contents**", ""]
    for title, _, ms in SUBJECTS:
        out.append(f"- [{title}](#{title.lower().replace(',', '').replace(' ', '-')}): " + ", ".join(f"[`{m}`](#halo{m})" for m in ms.split()))
    out.append("")
    for title, chapter, ms in SUBJECTS:
        out += [f"## {title}", ""]
        if chapter:
            out += [f"The equations are in [chapter {int(chapter[:2])}]({chapter}).", ""]
        for m in ms.split():
            out += module(m)
    return "\n".join(out).rstrip("\n") + "\n"


if __name__ == "__main__":
    text = build()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            raise SystemExit("docs/api/reference.md is not up to date: run python tools/make_api_reference.py")
    else:
        OUT.write_text(text, encoding="utf-8")
        print(OUT, len(text.splitlines()), "lines")
