"""Every name taken from a module of halo exists: imports, and module.name where the module was imported."""
import ast
import importlib
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
ROOT = Path(__file__).resolve().parents[1]
FILES = [f for d in ("src/halo", "tests", "tools", "examples") for f in sorted((ROOT / d).rglob("*.py"))]


def _lookup(module, name):
    M = importlib.import_module(module)
    if hasattr(M, name):
        return getattr(M, name)
    return importlib.import_module(f"{module}.{name}")               # a module not imported yet


def missing(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(ROOT)
    package = ".".join(rel.with_suffix("").parts[1:-1]) if rel.parts[0] == "src" else ""
    alias, bad = {}, []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            up = package.split(".")
            base = ".".join(up[:len(up) - n.level + 1] + ([n.module] if n.module else [])) if n.level else n.module or ""
            if base.split(".")[0] != "halo":
                continue
            for a in n.names:
                try:
                    o = _lookup(base, a.name)
                except ImportError:
                    bad.append(f"{rel}:{n.lineno} {base}.{a.name}")
                    continue
                if isinstance(o, types.ModuleType) and o.__name__.startswith("halo"):
                    alias.setdefault(a.asname or a.name, set()).add(o.__name__)
    local = {t.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) for t in [n]}
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias and n.value.id not in local:
            for mod in alias[n.value.id]:
                try:
                    _lookup(mod, n.attr)
                    break
                except ImportError:
                    pass
            else:
                bad.append(f"{rel}:{n.lineno} {n.value.id}.{n.attr}")
    return bad


def test_every_name_exists():
    assert [b for f in FILES for b in missing(f)] == []
