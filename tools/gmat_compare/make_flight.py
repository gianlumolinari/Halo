"""Let NASA GMAT write a flight with one burn, as a CCSDS OEM and as a report, to test how Halo reads files.

    python tools/gmat_compare/make_flight.py --gmat "~/Applications/GMAT R2026a"

The flight goes from low Earth orbit past the Moon (the case moon_flyby of tests/data/gmat_cases.json) with a burn of
12, -10, -5 m/s after 1.25 days and 417 seconds, between two points of the file. The planets come from DE421.
GMAT writes the states in the axes EarthMJ2000Eq, LunaMJ2000Eq and in its own rotating Earth-Moon axes.
Output: src/halo/data/example_flight.oem (the example of the page Your own trajectory), tests/data/gmat_flight.json.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from halo import gmat
from run_gmat import version

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"
BURN, T_BURN, STEP, DAYS = (0.012, -0.010, -0.005), 1.25 * 86400 + 417.0, 1200.0, 9.0
SYSTEMS = """
Create Barycenter Bary;
Bary.BodyNames = {Earth, Luna};
Create CoordinateSystem LunaMJ2000Eq;
LunaMJ2000Eq.Origin = Luna;
LunaMJ2000Eq.Axes = MJ2000Eq;
Create CoordinateSystem Turning;
Turning.Origin = Bary;
Turning.Axes = ObjectReferenced;
Turning.XAxis = R;
Turning.ZAxis = N;
Turning.Primary = Earth;
Turning.Secondary = Luna;
Create ImpulsiveBurn Burn;
Burn.CoordinateSystem = EarthMJ2000Eq;
Burn.Element1 = %s;
Burn.Element2 = %s;
Burn.Element3 = %s;
"""
OEM = """
Create EphemerisFile Oem;
Oem.Spacecraft = Sat;
Oem.Filename = '%s';
Oem.FileFormat = CCSDS-OEM;
Oem.StateType = Cartesian;
Oem.EpochFormat = UTCGregorian;
Oem.CoordinateSystem = EarthMJ2000Eq;
Oem.StepSize = IntegratorSteps;
Oem.WriteEphemeris = true;
"""


def run(console: Path, text: str, folder: Path, name: str):
    path, log = folder / f"{name}.script", folder / f"{name}.log"
    path.write_text(text)
    subprocess.run([str(console), "--logfile", str(log), "--run", str(path)], cwd=console.parent, capture_output=True, timeout=600)
    said = log.read_text(errors="replace")
    problems = re.findall(r"^.*(?:\*\*\*\* ERROR|Mission run failed).*$", said, re.M)
    if problems:
        raise SystemExit("GMAT refused the script:\n" + "\n".join(problems[:6]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gmat", default="~/Applications/GMAT R2026a")
    a = ap.parse_args()
    console = Path(a.gmat).expanduser().absolute() / "bin" / "GmatConsole"
    case = next(c for c in json.loads((DATA / "gmat_cases.json").read_text())["cases"] if c["name"] == "moon_flyby")
    go = "Propagate Prop(Sat) {Sat.ElapsedSecs = %r};\n"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        oem, rep = tmp / "flight.oem", tmp / "flight.txt"
        text = gmat.script(title=case["title"], center="EARTH", x0=case["x0"], et0=case["et0"], days=DAYS, bodies=case["bodies"], gm=case["gm"],
                           step=STEP, accuracy=1e-13, ephemeris="DE421", report=str(rep))
        head = text[:text.index("BeginMissionSequence;")] + SYSTEMS % BURN
        # the OEM: GMAT's own steps, at most STEP long; with a fixed step GMAT R2026a left out the last days
        run(console, head.replace("Prop.MaxStep = 86400.0;", f"Prop.MaxStep = {STEP};").replace("Prop.Accuracy = 1e-13;", "Prop.Accuracy = 1e-10;") + OEM % oem + "\nBeginMissionSequence;\n" + go % T_BURN +
            "Maneuver Burn(Sat);\n" + go % (DAYS * 86400 - T_BURN), tmp, "oem")
        cols = ["Sat.A1ModJulian", "Sat.UTCModJulian", "Sat.TDBModJulian", "Sat.UTCGregorian", "Sat.TAIGregorian"]
        cols += [f"Sat.{f}.{q}" for f in ("EarthMJ2000Eq", "LunaMJ2000Eq", "Turning") for q in ("X", "Y", "Z", "VX", "VY", "VZ")]
        report = "Report States " + " ".join(cols) + ";\n"
        n = int(T_BURN // STEP)
        rest = T_BURN - n * STEP
        run(console, head.replace("States.WriteHeaders = false;", "States.WriteHeaders = true;") + "\nBeginMissionSequence;\n" + report +
            f"For i = 1:{n};\n" + go % STEP + report + "EndFor;\n" + go % rest + "Maneuver Burn(Sat);\n" + go % (STEP - rest) + report +
            f"For i = 1:{int(DAYS * 86400 / STEP) - n - 1};\n" + go % STEP + report + "EndFor;\n", tmp, "report")
        lines = [re.split(r"\s{2,}", s.strip()) for s in rep.read_text().splitlines() if s.strip()]
        names, rows = lines[0], [q for q in lines if q != lines[0]]
        keep = sorted({*range(0, len(rows), 12), n - 1, n, n + 1, n + 2, len(rows) - 1})
        out = dict(gmat_version=version(console), ephemeris="DE421", burn_ms=[1e3 * v for v in BURN], t_burn=T_BURN, step=STEP, et0=case["et0"],
                   gm=case["gm"], columns=names, rows=[rows[i] for i in keep], index=keep)
        (DATA / "gmat_flight.json").write_text(json.dumps(out))
        (ROOT / "src" / "halo" / "data" / "example_flight.oem").write_text(oem.read_text())
        # one state, for `halo validate` and the Checks window
        row, at = rows[300], {c: j for j, c in enumerate(names)}
        state = {k: [float(row[at[f"Sat.{f}.{q}"]]) for q in ("X", "Y", "Z", "VX", "VY", "VZ")]
                 for k, f in (("earth", "EarthMJ2000Eq"), ("moon", "LunaMJ2000Eq"), ("turning", "Turning"))}
        (ROOT / "src" / "halo" / "data" / "checks_gmat_flight.json").write_text(json.dumps(
            {k: out[k] for k in ("gmat_version", "burn_ms", "t_burn", "et0")} | dict(et=case["et0"] + 300 * STEP, **state), indent=1))
    print(f"GMAT {out['gmat_version']}: {len(rows)} states, {len(keep)} kept; burn between points {n} and {n + 1}; OEM of {len(oem_lines())} lines")


def oem_lines():
    return (ROOT / "src" / "halo" / "data" / "example_flight.oem").read_text().splitlines()


if __name__ == "__main__":
    main()
