"""Run the stored cases in NASA GMAT and keep its answers.

    python tools/gmat_compare/run_gmat.py --gmat "~/Applications/GMAT R2026a"

The scripts come from halo.gmat, the same writer the app uses. Every number in
tests/data/gmat_reference.json was written by GMAT, none by Halo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from halo import gmat

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"


def fly(console: Path, case: dict, ephemeris: str, accuracy: float, folder: Path) -> dict:
    name = f"{case['name']}_{accuracy:g}"
    kw = dict(ephemeris=ephemeris)
    if case.get("j2") or case.get("field"):
        # the body with the fixed axis is placed by an SPK file, so the others come from the same file
        kw["ephemeris"] = str(console.parents[1] / "data" / "planetary_ephem" / "spk" / f"{ephemeris.lower()}.bsp")
        cof = folder / f"{name}.cof"
        gm, f = case["gm"][case["center"]], case.get("field")
        cof.write_text(gmat.field_file(gm, f["radius"], f["C"], f["S"]) if f else gmat.gravity_file(gm, case["j2"]["radius"], case["j2"]["value"]))
        kw["j2"] = dict(case["j2"] or {k: f[k] for k in ("degree", "radius", "turn")}, file=str(cof))
    if case.get("srp"):
        kw["srp"] = case["srp"]
    path = gmat.write(folder / f"{name}.script", title=case["title"], center=case["center"], x0=case["x0"],
                      et0=case["et0"], days=case["days"], bodies=case["bodies"], gm=case["gm"], step=case["step"],
                      accuracy=accuracy, **kw)
    log = folder / f"{name}.log"
    run = subprocess.run([str(console), "--logfile", str(log), "--run", str(path)], cwd=console.parent,
                         capture_output=True, text=True, errors="replace", timeout=900)
    text = log.read_text(errors="replace") if log.is_file() else run.stdout
    problems = re.findall(r"^.*(?:\*\*\*\* ERROR|Mission run failed).*$", text, re.M)
    if run.returncode or problems or not path.with_suffix(".txt").is_file():
        raise SystemExit(f"GMAT refused {name}:\n" + "\n".join(problems[:6] or [run.stdout[-800:]]))
    _, x = gmat.read_report(path.with_suffix(".txt"))
    # about 200 of the states are kept, the last always
    keep = sorted({*range(0, len(x), max(1, len(x) // 200)), len(x) - 1})
    return dict(t=[i * case["step"] for i in keep], x=x[keep].tolist())


def version(console: Path) -> str:
    out = subprocess.run([str(console), "--version"], cwd=console.parent, capture_output=True, text=True,
                         errors="replace").stdout
    found = re.search(r"R20\d\d\w", out + str(console))
    built = re.search(r"Build Date: (.+)", out)
    return (found.group(0) if found else "unknown") + (f" (built {built.group(1).strip()})" if built else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gmat", default="~/Applications/GMAT R2026a")
    ap.add_argument("--accuracy", type=float, default=1e-13)
    ap.add_argument("--cases", default=str(DATA / "gmat_cases.json"))
    ap.add_argument("--out", default=str(DATA / "gmat_reference.json"))
    a = ap.parse_args()
    console = Path(a.gmat).expanduser().absolute() / "bin" / "GmatConsole"
    if not console.exists():
        raise SystemExit(f"no GmatConsole in {console.parent}")
    raw = Path(a.cases).read_bytes()
    cases = json.loads(raw)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        flown = list(pool.map(lambda c: fly(console, c, cases["meta"]["ephemeris"], a.accuracy, Path(tmp)), cases["cases"]))
    out = dict(gmat_version=version(console), accuracy=a.accuracy, propagator="PrinceDormand78",
               ephemeris=cases["meta"]["ephemeris"], cases_sha256=hashlib.sha256(raw).hexdigest(),
               cases={c["name"]: r for c, r in zip(cases["cases"], flown)})
    Path(a.out).write_text(json.dumps(out))
    if a.out == ap.get_default("out"):
        # the last state of each flight without J2, for `halo validate` and the Checks window
        ends = [{k: c[k] for k in ("name", "title", "center", "bodies", "gm", "x0", "et0", "days", "srp", "shadow_radius", "field") if k in c}
                | dict(t_end=r["t"][-1], x_end=r["x"][-1]) for c, r in zip(cases["cases"], flown) if (c["bodies"] or c.get("field")) and not c["j2"]]
        (ROOT / "src" / "halo" / "data" / "checks_gmat.json").write_text(json.dumps(ends, indent=1))
    print(f"wrote {a.out}: GMAT {out['gmat_version']}, " + ", ".join(f"{k} {len(v['t'])}" for k, v in
                                                                      out["cases"].items()))


if __name__ == "__main__":
    main()
