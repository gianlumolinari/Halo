"""Write a trajectory as a script for NASA's General Mission Analysis Tool.

GMAT (Apache 2.0, https://sourceforge.net/projects/gmat/) flies a spacecraft
through a given force model, with finite burns, drag, eclipses and orbit
determination. The script written here starts it from a state found in Halo, in
the same axes, with the same bodies and the same gravitational parameters, so
the two programs can be compared and the mission carried on there.

    from halo import gmat
    gmat.write("transfer.script", center="EARTH", x0=x0, et0=et0, days=5.0, bodies=("MOON", "SUN"))

Syntax: GMAT User's Guide R2026a, "Spacecraft", "ForceModel", "Propagator",
"CelestialBody" and "SolarSystem". `tools/gmat_compare` runs these scripts in
GMAT and stores its answers in tests/data/gmat_reference.json.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import constants as C

# names of the bodies in GMAT; its planets are the barycentres of their systems
NAMES = {"SUN": "Sun", "MERCURY": "Mercury", "VENUS": "Venus", "EARTH": "Earth", "MOON": "Luna", "MARS": "Mars",
         "MARS_BARYCENTER": "Mars", "JUPITER": "Jupiter", "JUPITER_BARYCENTER": "Jupiter", "SATURN": "Saturn",
         "SATURN_BARYCENTER": "Saturn", "URANUS": "Uranus", "URANUS_BARYCENTER": "Uranus", "NEPTUNE": "Neptune",
         "NEPTUNE_BARYCENTER": "Neptune"}
BARYCENTRES = {"Mars": 4, "Jupiter": 5, "Saturn": 6, "Uranus": 7, "Neptune": 8}
ASCII = str.maketrans({"–": "-", "—": "-", "−": "-", "→": "to", "Δ": "delta ", "°": " deg", "₂": "2", "₁": "1", "×": "x"})
EPOCH_SHIFT = 2451545.0 - 2430000.0          # GMAT's modified Julian date counts from JD 2430000.0


def body_name(body: str) -> str:
    """GMAT's name of a body: MOON is Luna."""
    try:
        return NAMES[body.upper()]
    except KeyError:
        raise ValueError(f"{body} is not one of GMAT's own bodies; it has {', '.join(sorted(set(NAMES.values())))}. "
                         "Another body needs its own SPICE file there.") from None


def epoch(et: float) -> str:
    """TDB seconds past J2000 as GMAT's TDBModJulian."""
    return repr(EPOCH_SHIFT + float(et) / 86400.0)


def _number(x) -> str:
    return repr(float(x))


def gravity_file(gm: float, radius: float, j2: float) -> str:
    """A GMAT `.cof` gravity field with J2 alone (GM in km^3/s^2, radius in km).

    The file holds the normalised coefficient, C20 = -J2 / sqrt(5)."""
    return ("COMMENT   1\n"
            "J2 only, written by Halo\n"
            f"POTFIELD  2  0  1 {gm * 1e9:.14e} {radius * 1e3:.14e} 1.00000000000000e+00\n"
            f"RECOEF    2  0   {-j2 / np.sqrt(5.0):.14e}\n"
            "END\n")


def field_file(gm: float, radius: float, C, S) -> str:
    """A GMAT `.cof` file with the fully normalised coefficients C[n, m] and S[n, m] (GM in km^3/s^2, radius in km)."""
    N = len(C) - 1
    out = ["COMMENT   1", f"Degree and order {N}, written by Halo", f"POTFIELD{N:3d}{N:3d}  1 {gm * 1e9:20.14E} {radius * 1e3:20.14E} 1.00000000000000E+00"]
    out += [f"RECOEF  {n:3d}{m:3d}   {C[n][m]:21.14E}" + (f"{S[n][m]:21.14E}" if m else "") for n in range(2, N + 1) for m in range(n + 1)]
    return "\n".join(out + ["END"]) + "\n"


def force_terms(case: dict) -> dict:
    """The arguments of EphemerisNBody for the sunlight (`srp`) and the gravity field (`field`) of a stored comparison case.

    GMAT counts the days of `turn` in its own time scale A.1, which is 32.150 s behind TDB."""
    from .gravity import GravityField
    out = {}
    if case.get("srp"):
        q = case["srp"]                                                        # pressure at 1 au: flux / speed of light
        out = dict(srp_k=q["cr"] * q["area_m2"] / q["mass_kg"] * q["flux"] / 299792458.0 * C.AU**2 * 1e-3, srp_shadow="conical",
                   shadow_radius=case["shadow_radius"])
    if case.get("field"):
        q = case["field"]
        w0, rate = np.radians(q["turn"])
        out["gravity_field"] = GravityField("field", case["gm"][case["center"]], q["radius"], np.array(q["C"]), np.array(q["S"]),
                                            w0=float((w0 + rate * (case["et0"] - 32.1496) / 86400.0) % (2 * np.pi)), wdot=float(rate / 86400.0), slot=6)
    return out


def script(*, center: str, x0, et0: float, days: float, bodies=(), gm: dict | None = None, burns=(),
           step: float = 600.0, report: str = "halo_states.txt", ephemeris: str = "DE424",
           j2: dict | None = None, srp: dict | None = None, accuracy: float = 1e-12,
           title: str = "", notes=(), end=None) -> str:
    """The text of a GMAT script that flies a state (km, km/s; J2000 axes at
    `center`) for `days`, starting at `et0` (TDB seconds past J2000).

    bodies    point masses besides the centre
    gm        gravitational parameters in km^3/s^2 (Halo's own by default)
    burns     impulses (days after the start, [dvx, dvy, dvz] in km/s, J2000)
    step      seconds between the states written to `report`
    ephemeris one that GMAT carries (DE405, DE421, DE424) or an SPK file. GMAT
              turns SPK files from ICRF to its J2000 axes by an angle that
              changes with time (its Moon moves by up to 80 m), so prefer a name
    j2        dict(value, radius, file): the centre keeps a fixed axis along
              J2000 z, and `file` is what `gravity_file` wrote. For a larger
              field: dict(degree, radius, file) with the file of `field_file`,
              and turn=(degrees at J2000, degrees per day) if the body turns
              (see `force_terms` for the time scale)
    srp       dict(cr, area_m2, mass_kg, flux): pressure of the sunlight on a
              sphere, flux in W/m^2 at 1 au; GMAT takes the shadow of the centre
              into account
    notes     lines written as comments at the top
    end       Halo's own last state, written as a comment to compare with
    """
    x0 = np.asarray(x0, float)
    if x0.shape != (6,) or not np.all(np.isfinite(x0)):
        raise ValueError("the starting state needs six finite numbers: position in km, velocity in km/s")
    if not days > 0 or not step > 0:
        raise ValueError("the time of flight and the output step must be positive")
    gm = {k.upper(): float(v) for k, v in (gm or {}).items()}
    names = [center.upper()] + [b.upper() for b in bodies if b.upper() != center.upper()]
    mu = {b: gm.get(b, C.GM[b] if b == names[0] else C.gm_of_system(b)) for b in names}
    c = body_name(names[0])
    out = [f"% {title}" if title else "% Trajectory written by Halo",
           "% State in km and km/s, J2000 axes, TDB epoch. Open it in GMAT, or run: GmatConsole --run this_file.script"]
    out += [f"% {n}" for n in notes]
    if end is not None:
        end = np.asarray(end, float)
        out += [f"% GMAT writes the states to {report}",
                "% Halo's own last state, position [km] and velocity [km/s]:",
                "%   " + "  ".join(f"{v:.6f}" for v in end[:3]) + "    " + "  ".join(f"{v:.9f}" for v in end[3:])]
    out += [""]
    spk = str(ephemeris).lower().endswith(".bsp")
    if spk:
        out += ["SolarSystem.EphemerisSource = 'SPICE';", f"SolarSystem.SPKFilename = '{ephemeris}';"]
        out += [f"{body_name(b)}.NAIFId = {BARYCENTRES[body_name(b)]};" for b in names if body_name(b) in BARYCENTRES]
    else:
        out += [f"SolarSystem.EphemerisSource = '{ephemeris}';"]
    out += [f"{body_name(b)}.Mu = {_number(mu[b])};" for b in names if not (j2 and b == names[0])]
    if j2:
        # the Earth's own axis in GMAT follows precession and nutation: a body
        # of the same mass and place, with a fixed axis, is what Halo models
        naif = {"Earth": 399, "Luna": 301, "Venus": 299, "Mercury": 199}.get(c)
        if naif is None or not spk:
            raise ValueError("J2 needs an SPK file and Mercury, Venus, the Earth or the Moon as the centre")
        out += ["", "Create Planet Centre;", f"Centre.NAIFId = {naif};", "Centre.CentralBody = 'Sun';",
                f"Centre.OrbitSpiceKernelName = {{'{ephemeris}'}};", f"Centre.Mu = {_number(mu[names[0]])};",
                f"Centre.EquatorialRadius = {_number(j2['radius'])};", "Centre.Flattening = 0;",
                "Centre.RotationDataSource = 'IAUSimplified';", "Centre.SpinAxisRAConstant = -90;",
                "Centre.SpinAxisRARate = 0;", "Centre.SpinAxisDECConstant = 90;", "Centre.SpinAxisDECRate = 0;",
                *(f"Centre.{k} = {_number(v)};" for k, v in zip(("RotationConstant", "RotationRate"), j2.get("turn", (0.0, 0.0))))]
        c = "Centre"
    if c == "Earth":
        axes = "EarthMJ2000Eq"
    else:
        axes = f"{c}Axes"
        out += ["", f"Create CoordinateSystem {axes};", f"{axes}.Origin = {c};", f"{axes}.Axes = MJ2000Eq;"]
    out += ["", "Create Spacecraft Sat;", "Sat.DateFormat = TDBModJulian;", f"Sat.Epoch = '{epoch(et0)}';",
            f"Sat.CoordinateSystem = {axes};", "Sat.DisplayStateType = Cartesian;"]
    out += [f"Sat.{k} = {_number(v)};" for k, v in zip(("X", "Y", "Z", "VX", "VY", "VZ"), x0)]
    if srp:
        out += [f"Sat.{k} = {_number(srp[q])};" for k, q in (("DryMass", "mass_kg"), ("Cr", "cr"), ("SRPArea", "area_m2"))]
    points = [body_name(b) for b in (names[1:] if j2 else names)]
    out += ["", "Create ForceModel Forces;", f"Forces.CentralBody = {c};"]
    if j2:
        out += [f"Forces.PrimaryBodies = {{{c}}};"]
    if points:
        out += [f"Forces.PointMasses = {{{', '.join(points)}}};"]
    if j2:
        n = j2.get("degree", 0)
        out += [f"Forces.GravityField.{c}.Degree = {n or 2};", f"Forces.GravityField.{c}.Order = {n};",
                f"Forces.GravityField.{c}.PotentialFile = '{j2['file']}';"]
    out += ["Forces.Drag = None;"]
    out += ["Forces.SRP = On;", "Forces.SRP.SRPModel = Spherical;", f"Forces.SRP.Flux = {_number(srp['flux'])};", f"Forces.SRP.Nominal_Sun = {_number(C.AU)};"] if srp else ["Forces.SRP = Off;"]
    out += ["Forces.RelativisticCorrection = Off;", "Forces.ErrorControl = RSSStep;"]
    out += ["", "Create Propagator Prop;", "Prop.FM = Forces;", "Prop.Type = PrinceDormand78;",
            f"Prop.Accuracy = {accuracy:g};", f"Prop.InitialStepSize = {_number(min(60.0, step))};", "Prop.MinStep = 0;",
            f"Prop.MaxStep = {_number(max(step, 86400.0))};", "Prop.MaxStepAttempts = 200;"]
    burns = sorted((float(t), np.asarray(dv, float)) for t, dv in burns)
    if burns and (burns[0][0] < 0 or burns[-1][0] > days):
        raise ValueError("every burn must be within the time of flight")
    for i, (_, dv) in enumerate(burns, 1):
        out += ["", f"Create ImpulsiveBurn Burn{i};", f"Burn{i}.CoordinateSystem = {axes};"]
        out += [f"Burn{i}.Element{k} = {_number(v)};" for k, v in enumerate(dv, 1)]
    row = f"Report States Sat.TDBModJulian {' '.join(f'Sat.{axes}.{k}' for k in ('X', 'Y', 'Z', 'VX', 'VY', 'VZ'))};"
    out += ["", "Create ReportFile States;", f"States.Filename = '{report}';", "States.Precision = 16;",
            "States.ColumnWidth = 26;", "States.WriteHeaders = false;", "", "Create Variable i;", "",
            "BeginMissionSequence;", "", row]
    at = 0.0
    for i, t in enumerate([b[0] for b in burns] + [days], 1):
        span = (t - at) * 86400.0
        n = int(np.floor(span / step + 1e-9))
        rest = span - n * step
        if n:
            out += [f"For i = 1:{n};", f"   Propagate Prop(Sat) {{Sat.ElapsedSecs = {_number(step)}}};", f"   {row}",
                    "EndFor;"]
        if rest > 1e-6:
            out += [f"Propagate Prop(Sat) {{Sat.ElapsedSecs = {_number(rest)}}};", row]
        if i <= len(burns):
            out += [f"Maneuver Burn{i}(Sat);", row]
        at = t
    # GMAT refuses a script with any character outside ASCII, even in a comment
    return ("\n".join(out) + "\n").translate(ASCII).encode("ascii", "replace").decode()


def last_state(*, center: str, x0, et0: float, days: float, bodies=(), gm: dict | None = None, burns=(), **_) -> np.ndarray:
    """Halo's state [km, km/s] at the end of the flight that `script` describes (DE440, or two-body without `bodies`)."""
    from .models import EphemerisNBody, TwoBody
    from .propagate import propagate
    x = np.asarray(x0, float).copy()
    gm = {k.upper(): float(v) for k, v in (gm or {}).items()}
    if bodies:
        m = EphemerisNBody(center=center, bodies=tuple(bodies), et_ref=float(et0), lstar=float(np.linalg.norm(x[:3])), span=(-1.0, days + 1.0),
                           slot=6,
                           gm={b: gm.get(b.upper(), C.GM[b.upper()] if b == center else C.gm_of_system(b)) for b in (*bodies, center)})
    else:
        m = TwoBody(mu=gm.get(center.upper(), C.GM[center.upper()]), center=center, frame="J2000")
    at = 0.0
    for t, dv in [*sorted(((float(t), dv) for t, dv in burns), key=lambda b: b[0]), (float(days), np.zeros(3))]:
        if t > at:
            y = m.from_dim(x) if bodies else x
            a, b = (float(m.tau(et0 + q * 86400.0)) for q in (at, t)) if bodies else (at * 86400.0, t * 86400.0)
            y = propagate(m, y, a, b, rtol=1e-12, atol=1e-12).xf
            x = np.asarray(m.to_dim(y) if bodies else y, float)
        x = x + np.r_[0.0, 0.0, 0.0, np.asarray(dv, float)]
        at = t
    return x


def write(path, **kw) -> Path:
    """Write `script(**kw)`; the report goes beside it unless told otherwise."""
    path = Path(path)
    kw.setdefault("report", str(path.with_suffix(".txt").resolve()))
    path.write_text(script(**kw), encoding="utf-8")
    return path


def read_report(path) -> tuple[np.ndarray, np.ndarray]:
    """(TDB seconds past J2000, states [km, km/s]) of a report GMAT wrote."""
    # The clock column gathers rounding of about 0.1 ms a day while the states stay
    # exact: compare states at the times that were asked for, not at these.
    a = np.atleast_2d(np.loadtxt(path))
    return (a[:, 0] - EPOCH_SHIFT) * 86400.0, a[:, 1:7]
