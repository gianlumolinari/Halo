"""The "Code" button: the result on the page as a script that computes it again.

`code_for(page)` returns a `Code`: a standalone Python script, the same script for MATLAB, a short version that uses
the Halo library, and the values on the page that the scripts must print. The texts are in `code_templates`;
tests/test_code_export.py runs all of them and compares the numbers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .. import constants as K
from . import code_templates as T
from . import code_templates_ephemeris as TE
from . import code_templates_orbits as TO
from . import code_templates_torus as TT

DAY = 86400.0


@dataclass
class Code:
    title: str
    python: str = ""
    matlab: str = ""
    halo: str = ""
    expect: dict = field(default_factory=dict)      # printed name -> (value on the page, tolerance)
    note: str = ""
    gmat: str = ""                                  # script for NASA's GMAT, on the pages whose result is a flight
    gmat_end: object = None                         # Halo's last state of that flight, also in the script
    page: str = ""                                  # every computation of the page, with the library


class NothingToShow(Exception):
    """The page has no result yet; the message says what to do."""


# --------------------------------------------------------------------------- filling the templates
def _num(v, ml):
    v = float(v)
    if v != v:
        return "NaN" if ml else "np.nan"
    if v == int(v) and abs(v) < 1e15:
        return str(int(v)) if ml else f"{v:.1f}"
    return repr(v)


def _val(v, ml):
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return str(v).lower() if ml else str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return _num(v, ml)
    v = np.asarray(v)
    if v.dtype.kind in "iu" and v.ndim == 1:
        return "[" + ", ".join(str(int(q)) for q in v) + "]"
    if v.ndim == 1:
        return "[" + ", ".join(_num(q, ml) for q in v) + "]"
    rows = [", ".join(_num(q, ml) for q in r) for r in v]
    return "[" + ("; ...\n    ".join(rows) if ml else ",\n     ".join(f"[{r}]" for r in rows)) + "]"


def fill(text, ml=False, **kw):
    for _ in range(3):                      # a value may itself hold placeholders
        text = re.sub(r"<<(\w+)>>", lambda m: _val(kw[m.group(1)], ml), text)
        if "<<" not in text:
            break
    return text


def _name(b):
    return str(b).replace("_BARYCENTER", "").title()


def with_gmat(code, *, center, x0, et0, days, bodies=(), burns=(), step=None, gm=None, notes=()):
    """Add the flight as a GMAT script. A body or a system GMAT does not have leaves the code as it is."""
    from .. import gmat
    if any(b.upper() not in gmat.NAMES for b in (center, *bodies)):
        return code
    kw = dict(center=center, x0=np.asarray(x0, float), et0=float(et0), days=float(days), bodies=tuple(bodies), burns=burns, gm=gm)
    code.gmat_end = gmat.last_state(**kw)
    stem = re.sub(r"[^A-Za-z0-9]+", "_", code.title).strip("_").lower()[:40]
    code.gmat = gmat.script(**kw, step=step or max(60.0, round(days * DAY / 500 / 60) * 60.0), report=f"{stem}.txt", title=code.title, end=code.gmat_end,
                            notes=notes)
    return code


OTHER_EPHEMERIS = "GMAT uses DE424 and Halo DE440: the Moon differs by about 2 m, and a flight past it by more."


def _synodic_flight(code, m, x0, period, et0, turns=1.0):
    """The same start in the ephemeris model, for the pairs of bodies GMAT has."""
    from .. import fidelity, spice
    key = "-".join(p.lower() for p in m.primaries)
    cfg = fidelity._EPHEM_CFG.get(key)
    if cfg is None:
        return code
    p1, p2 = m.primaries
    x = spice.synodic_to_inertial(np.asarray(x0, float), et0, p1, p2, "J2000", center=cfg["center"])
    return with_gmat(code, center=cfg["center"], x0=x, et0=et0, days=turns * period * m.tstar / DAY, bodies=cfg["bodies"], notes=(
        "The orbit of the circular three-body problem, started at this date with the true positions of the bodies.",
        "It does not close there. On the page Periodic orbits, the ephemeris tab corrects it.", OTHER_EPHEMERIS))


# --------------------------------------------------------------------------- pages
def orbit_basics(page):
    from .. import orbit as O
    el, et = page.elements(), page.epoch()
    body = O.Body.get(page.body_name(), et, zonal=page.zonal.isChecked())
    if not 0 <= el.e < 1:
        raise NothingToShow("The script needs an ellipse (eccentricity below 1).")
    d = O.derived(el, body)
    dr = O.drift_summary(el, body)
    deg = el.as_deg()
    earth = body.name == "EARTH"
    kw = dict(title=f"Orbit about {'the ' if body.name in ('EARTH', 'MOON', 'SUN') else ''}{_name(body.name)}", body=_name(body.name),
              mu=body.mu, R=body.R, a=el.a, e=el.e, i=deg["i"], raan=deg["raan"], argp=deg["argp"], nu=deg["nu"], J2=body.J2,
              R_ref=body.R_ref, R_eq=body.R_eq, last=7 if body.J2 else 6,
              frame="equator (J2000)" if earth else "body, then to J2000")
    x = d["state_j2000"]
    expect = {"period_min": (d["period"] / 60, 1e-4), "periapsis_altitude_km": (d["hp"], 1e-3), "apoapsis_altitude_km": (d["ha"], 1e-3),
              "v_periapsis_km_s": (d["vp"], 1e-6), "v_apoapsis_km_s": (d["va"], 1e-6)}
    expect.update({f"{c}_km": (x[k], 1e-3) for k, c in enumerate("xyz")})
    expect.update({f"v{c}_km_s": (x[3 + k], 1e-6) for k, c in enumerate("xyz")})
    if body.J2:
        expect.update(raan_rate_deg_day=(dr["raan_dot"], 1e-6), argp_rate_deg_day=(dr["argp_dot"], 1e-6))
    if body.name == "SUN":                                  # 1 au is 1.5e8 km: compare to a relative 1e-10
        expect = {k: (v, max(t, 1e-9 * abs(v))) for k, (v, t) in expect.items()}
    py = fill(T.ORBIT_PY, axes="" if earth else T.ORBIT_PY_AXES, j2=T.ORBIT_PY_J2 if body.J2 else "", **kw)
    ml = fill(T.ORBIT_M, True, axes="" if earth else T.ORBIT_M_AXES, j2=T.ORBIT_M_J2 if body.J2 else "", **kw)
    halo = f'''# {kw["title"]}, with the Halo library
import numpy as np
from halo import orbit as O

et = {et!r}          # epoch: TDB seconds past J2000
body = O.Body.get({body.name!r}, et, zonal={page.zonal.isChecked()!r})
el = O.Elements(a={el.a!r}, e={el.e!r}, i=np.radians({deg["i"]!r}),
                raan=np.radians({deg["raan"]!r}), argp=np.radians({deg["argp"]!r}), nu=np.radians({deg["nu"]!r}))
d = O.derived(el, body)                      # size, speeds, state
drift = O.drift_summary(el, body)            # secular effect of J2 [deg/day]
print(f"period_min = {{d['period'] / 60:.6f}}")
for name, value in zip(("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"), d["state_j2000"]):
    print(f"{{name}} = {{value:.9f}}")
print(f"raan_rate_deg_day = {{drift['raan_dot']:.8f}}")

season = O.eclipse_season(el, body, et, 365)      # angle to the Sun and time in shadow, day by day
print(sorted(season) if isinstance(season, dict) else season)
'''
    return with_gmat(Code(kw["title"], py, ml, halo, expect=expect), center=body.name, x0=x, et0=et, days=d["period"] / DAY, gm={body.name: body.mu},
                     notes=("One period in the field of a point mass: the last state is the first one.",
                            "For the drift of the orbit, give the central body a gravity field: Forces.PrimaryBodies and Forces.GravityField."))


def _model_parts(m):
    p1, p2 = (_name(p) for p in m.primaries)
    both = p2 == "Earth" and m.mu > 3.02e-6                  # Sun–Earth: the smaller mass is that of the Earth and the Moon
    return dict(p1=p1, p2=p2, p2_all="Earth and Moon" if both else p2, mu=m.mu, lstar=m.lstar, tstar=m.tstar)


def periodic_orbit(m, x0, period, title, n_plot=1500):
    """Scripts for one periodic orbit of the CR3BP with start x0 and period [TU]."""
    from .. import cr3bp
    x0 = np.asarray(x0, float)
    po = cr3bp.PeriodicOrbit(m, x0, float(period))
    nu = po.stability
    digits = 5 if nu < 50 and period < 8 else 7 if nu < 1e4 else 9
    planar = np.abs(x0[[2, 5]]).max() < 1e-12
    xz, ax = np.abs(x0[[1, 3, 5]]).max() < 1e-9, np.abs(x0[[1, 2, 3]]).max() < 1e-9
    kw = _model_parts(m)
    kw.update(title=title, guess=np.round(x0, digits), n_plot=n_plot)
    if xz or ax:
        free, zero = ([0, 2, 4], [1, 3, 5]) if xz else ([0, 4, 5], [1, 2, 3])
        kw.update(time=round(period / 2, digits), factor="2 * ", tol="1e-10",
                  zero_note=("\n# Because of the symmetry, half a period is enough: the orbit "
                             + ("starts on the xz-plane at a right angle and must cross it at a right angle again."
                                if xz else "starts on the x-axis at a right angle and must cross it at a right angle again.")))
        why = "x, z and vy" if xz else "x, vy and vz"
        wz = "y, vx and vz" if xz else "y, z and vx"
        pk = dict(why=f"# state = x, y, z, vx, vy, vz: {why} may change, {wz} are zero at the start and must be zero at the end", free=free, zero=zero,
                  error="end[zero]", jac="Phi[np.ix_(zero, free)]")
        mk = dict(why=f"% state = x, y, z, vx, vy, vz: {why} may change, {wz} are zero at the start and must be zero at the end",
                  free=[q + 1 for q in free], zero=[q + 1 for q in zero], error="stop(zero)", jac="Phi(zero, free)")
    else:
        kw.update(time=round(float(period), digits), factor="", tol="1e-9",
                  zero_note="\n# After one period the state must be the starting state again.")
        pk = dict(why="# all six numbers of the state may change", free=[0, 1, 2, 3, 4, 5], zero=[0, 1, 2, 3, 4, 5],
                  error="end - state", jac="Phi - np.eye(6)")
        mk = dict(why="% all six numbers of the state may change", free=[1, 2, 3, 4, 5, 6], zero=[1, 2, 3, 4, 5, 6],
                  error="stop - state", jac="Phi - eye(6)")
    kw["zero_note"], znote = "", kw["zero_note"]
    py = fill(T.PERIODIC_PY, model=T.CR3BP_PY, dim=2 if planar else 3, proj="" if planar else 'projection="3d"', **{**kw, **pk, "zero_note": znote})
    ml = fill(T.PERIODIC_M, True, model=T.CR3BP_M, view="" if planar else "view(35, 25)\n",
              **{**kw, **mk, "factor": kw["factor"].replace(" ", ""), "zero_note": znote.replace("\n#", "\n%")})
    family = '''family = cr3bp.continue_family(m, orbit, n=20)         # its neighbours, by pseudo-arclength continuation
print("Jacobi constants of the family:", family.jacobi)
''' if xz else ""
    halo = f'''# {title}, with the Halo library
import numpy as np
from halo import cr3bp
from halo.models import CR3BP

m = CR3BP(mu={float(m.mu)!r}, lstar={float(m.lstar)!r}, tstar={float(m.tstar)!r}, primaries={tuple(m.primaries)!r})
orbit = cr3bp.PeriodicOrbit(m, np.array({x0.tolist()!r}), {float(period)!r}, symmetry={'xz' if xz else 'x-axis' if ax else 'none'!r})
print(f"period_days = {{orbit.period * m.tstar / 86400:.8f}}")
print(f"jacobi_constant = {{orbit.jacobi:.10f}}")
print(f"stability_index = {{orbit.stability:.6f}}")
print("lowest passes over the two bodies [km]:", orbit.min_altitudes_km())
path = orbit.states(1000)                            # path.t, path.x
{family}'''
    rel = 1e-5 if digits < 9 else 1e-4
    expect = dict(period_days=(period * m.tstar / DAY, rel * period * m.tstar / DAY), jacobi_constant=(po.jacobi, 1e-5),
                  stability_index=(nu, max(5e-3 * nu, 1e-3)))
    return Code(title, py, ml, halo, expect=expect)


def into_ephemeris(page, r, title):
    """Scripts for the orbit on the ephemeris tab: from the CR3BP to a continuous trajectory of the ephemeris model."""
    from .. import ephemeris_system as E
    from .. import spice
    m, system = r["model"], r["system"]
    p1, p2 = m.primaries
    first = r["et0"]
    with E.planet_centres(system):
        eph = E.model(system, m, first, r["days"])
        code = {b: str(spice.naif(b)) for b in (r["center"], p1, p2, *r["bodies"])}
        mu_real = spice.gm(p2) / (spice.gm(p1) + spice.gm(p2))
    files = E.kernels(system, first - DAY, first + (r["days"] + 1) * DAY)
    kw = _model_parts(m)
    own = any("moons" in f for f in files)
    note = ("made from JPL Horizons and kept by Halo" if own else "the moons of Jupiter by IMCCE" if len(files) > 1 else "")
    note = f". The files are on this computer{': ' + note if note else ''}; de440s.bsp is also at\n# naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets"
    extra = [b for b in r["bodies"] if b not in m.primaries]
    flat = r["center"] in E.OBLATENESS
    kw.update(title=title, tstar=E.time_unit(m), x0=r["x0_cr3bp"], period=float(r["period"]), revs=int(r["revs"]), per_rev=int(r["patches_per_rev"]), et0=float(first),
              date=S_date(r["epoch"]), centre=code[r["center"]], first=code[p1], second=code[p2], gm=float(eph.gm[r["center"]]), mu_real=float(mu_real),
              others_names=", ".join(_name(b) for b in r["bodies"]), samples=int(r["samples"]), base=20001,
              radius1=float(K.RADIUS.get(p1, 0.0)), radius2=float(K.RADIUS.get(p2, 0.0)), centre_name=_name(r["center"]),
              centre_alone=", without the Moon" if r["center"] == "EARTH" else ", without its moons" if r["center"] in ("JUPITER", "SATURN", "URANUS", "NEPTUNE", "PLUTO") else "",
              j2_value=float(eph.j2), j2_radius=float(eph.j2_radius), pole=np.asarray(eph.pole, float))
    steps = [0.0, 0.25, 0.5, 0.75, 1.0] if r["method"] == "homotopy" else [1.0]
    py = fill(TE.EPHEMERIS_PY, **kw, kernel_note=note, kernels=repr(files), others=repr({code[b]: float(eph.gm[b]) for b in r["bodies"]}),
              steps=repr(steps), extra=repr([code[b] for b in extra]), j2=TE.J2_PY if flat else "", j2_body=TE.J2_BODY_PY if flat else "",
              j2_centre=TE.J2_CENTRE_PY if flat else "")
    ml = fill(TE.EPHEMERIS_M, True, **kw, kernel_note=note.replace("\n#", "\n%"), kernels="{" + ", ".join(f"'{f}'" for f in files) + "}",
              codes="{" + ", ".join(f"'{code[b]}'" for b in r["bodies"]) + "}", gms=np.array([eph.gm[b] for b in r["bodies"]]),
              extra_mask=np.array([int(b in extra) for b in r["bodies"]]), steps=np.array(steps))
    halo = f'''# {title}, with the Halo library
import numpy as np
from halo import workflows as W
from halo.cr3bp import PeriodicOrbit
from halo.models import CR3BP

m = CR3BP(mu={float(m.mu)!r}, lstar={float(m.lstar)!r}, tstar={float(m.tstar)!r}, primaries={tuple(m.primaries)!r})
orbit = PeriodicOrbit(m, np.array({[float(q) for q in r["x0_cr3bp"]]!r}), {float(r["period"])!r})
out = W.ephemeris_orbit(orbit, {system!r}, revs={int(r["revs"])}, epoch_mjd={float(r["epoch"])!r}, patches_per_rev={int(r["patches_per_rev"])})
if not out["ok"]:
    print("The iteration did not converge; the numbers are those of the last iteration.")
print(f"flight_days = {{out['days']:.6f}}")
print(f"farthest_from_cr3bp_km = {{out['max_dev_km']:.2f}}")
print(f"largest_gap_m = {{out['gap_km'] * 1e3:.6f}}")
# out["synodic"]: trajectory in the rotating frame; out["inertial"]: relative to the larger primary [km]; out["t"]: epochs
'''
    alt, dev = r["altitude_km"], r["max_dev_km"]
    # there are more unknowns than conditions, so paths without gaps lie side by side; from a poor initial guess round-off decides which one is found
    far = r["method"] == "homotopy"
    part = 1e-2 if far else 2e-3
    expect = dict(flight_days=(r["days"], 1e-4 * r["days"]), farthest_from_cr3bp_km=(dev, max(part * dev, 1.0)),
                  lowest_over_first_km=(alt[0], max(part * abs(alt[0]), 1.0)), lowest_over_second_km=(alt[1], max(part * abs(alt[1]), 1.0)),
                  largest_gap_m=(0.0, 1.0))
    note = "The MATLAB version needs Mice, the SPICE toolkit of NAIF."
    if far:
        note += (" The initial approximation is far from a solution of the ephemeris model here. Neighbouring solutions exist, and the one that is found depends on round-off: "
                 "distances can differ from the page by some tenths of a percent. The scripts can take some minutes.")
    return Code(title, py, ml, halo, expect=expect, note=note)


def S_date(mjd):
    from ..workflows import mjd2000_to_date
    return mjd2000_to_date(mjd)[:16].replace("T", " ")


def periodic(page):
    if page.tabs.shown() is page.eph:
        key, r = getattr(page, "_eph", None) or (None, None)
        if r is None or key != page.orbit_key() or not r["ok"]:
            raise NothingToShow("Press “Correct in the ephemeris model” first; the code is for the trajectory it finds.")
        m = r["model"]
        return _corrected_flight(into_ephemeris(page, r, f"From the CR3BP to the ephemeris, {_name(m.primaries[0])}–{_name(m.primaries[1])}"), r)
    if page.tabs.shown() is page.station_tab:
        return station_keeping(page.station_tab)
    if page.tabs.shown() is page.torus_tab:
        return torus(page.torus_tab)
    if page.tabs.shown() is page.special_tab and page.special_tab.result:
        r = page.special_tab.result
        if r["quasi_periodic"]:
            raise NothingToShow("A quasi-periodic orbit needs an invariant torus: see halo.special_orbits and halo.tori.")
        c = periodic_orbit(r["model"], r["x0"], r["period_tu"], f"{r['name']} orbit, Earth–Moon", n_plot=4000)
        return _synodic_flight(c, r["model"], r["x0"], r["period_tu"], _start(page))
    po = page._po
    if po is None:
        raise NothingToShow("Press “Compute family” first; the code is for the orbit you select.")
    kind = (po.family or "periodic").replace("halo N", "halo (north)").replace("halo S", "halo (south)")
    c = periodic_orbit(po.model, po.x0, po.period, f"{kind[:1].upper() + kind[1:]} orbit, "
                                                   f"{_name(po.model.primaries[0])}–{_name(po.model.primaries[1])}")
    key, r = getattr(page, "_eph", None) or (None, None)
    if r is None or key != page.orbit_key() or not r["ok"]:
        return _synodic_flight(c, po.model, po.x0, po.period, _start(page))
    return _corrected_flight(c, r)


def _corrected_flight(c, r):
    """The corrected path as a flight for GMAT, as long as the errors stay small."""
    from .. import cr3bp
    from ..ephemeris_system import CENTRES
    if r["center"] in CENTRES:                              # the oblateness of the planet is not in the GMAT script
        return c
    # errors grow by about 2 nu a turn: fly while a metre stays below some 100 km
    nu = cr3bp.PeriodicOrbit(r["model"], r["x0_cr3bp"], float(r["period"])).stability
    turns = min(r["revs"], max(1, int(np.log(1e5) / np.log(max(2 * nu, 1.0 + 1e-9)))))
    return with_gmat(c, center=r["center"], x0=r["x0"], et0=r["et0"], days=r["days"] * turns / r["revs"], bodies=r["bodies"], notes=(
        f"The orbit corrected in the ephemeris model on the page, {turns} of its {r['revs']} revolutions, without impulses.", OTHER_EPHEMERIS))


def _start(page):
    """The epoch on the page [TDB seconds past J2000], or 1 January 2030."""
    from .. import spice
    d = getattr(page, "eph_epoch", None)
    return float(spice.utc2et((d.date().toString("yyyy-MM-dd") if d is not None else "2030-01-01") + "T00:00:00"))


def correction(page):
    """Newton's method from the guess on the page, held value and shortened steps included."""
    if page.tabs.shown() is page.shooting:
        return multiple_shooting(page.shooting)
    dc = page._dc
    if not dc or not dc["converged"]:
        raise NothingToShow("Correct a guess first. This one does not lead to an orbit.")
    m, its, spatial = dc["model"], dc["iterations"], dc["is_3d"]
    x, half, po = its[0]["x0"], its[0]["Th"], page.orbit()
    kw = _model_parts(m)
    title = f"Differential correction, {kw['p1']}–{kw['p2']}"
    kw.update(title=title, guess=x, half=half, steps=max(12, len(its)), held="z0" if spatial else "x0", and_vz=" and vz" if spatial else "")
    free, zero, fam = ([0, 4], [1, 3, 5], [0, 2, 4]) if spatial else ([4], [1, 3], [0, 4])
    one = lambda q: [k + 1 for k in q]  # noqa: E731
    py = fill(T.CORRECT_PY, model=T.CR3BP_PY, free=free, zero=zero, free_family=fam, dim=3 if spatial else 2, proj='projection="3d"' if spatial else "", **kw)
    ml = fill(T.CORRECT_M, True, model=T.CR3BP_M, free=one(free), zero=one(zero), free_family=one(fam), view="view(35, 25)\n" if spatial else "", **kw)
    halo = f'''# {title}, with the Halo library
import numpy as np
from halo import cr3bp
from halo.cr3bp_advanced import differential_correction_trace

out = differential_correction_trace({dc["system"]!r}, guess=({float(x[0])!r}, {float(x[2])!r}, {float(x[4])!r}, {float(half)!r}))      # x0, z0, vy0, T/2
for it in out["iterations"]:
    print(it["k"], it["residual"], it["x0"], it["Th"])                  # F, DF and step are there too
last = out["iterations"][-1]
orbit = cr3bp.PeriodicOrbit(out["model"], last["x0"], 2 * last["Th"], symmetry="xz")
print(f"period_days = {{last['period_days']:.8f}}")
print(f"jacobi_constant = {{orbit.jacobi:.10f}}")
print(f"stability_index = {{orbit.stability:.6f}}")
family = cr3bp.continue_family(out["model"], orbit, n=20)               # its neighbours, by pseudo-arclength continuation
print("Jacobi constants of the family:", family.jacobi)
'''
    nu, days = po.stability, its[-1]["period_days"]
    expect = dict(first_error=(its[0]["residual"], 1e-8), iterations=(len(its) - 1, 0), period_days=(days, 1e-7 * days),
                  jacobi_constant=(po.jacobi, 1e-8), stability_index=(nu, max(1e-3 * nu, 1e-4)))
    return _synodic_flight(Code(title, py, ml, halo, expect=expect), m, po.x0, po.period, _start(page))


def multiple_shooting(tab):
    """Newton's method for the arcs on the page."""
    run = tab.runs and tab.runs[0]
    if not run or not run["converged"]:
        raise NothingToShow("These arcs do not lead to an orbit. Take more arcs or a smaller error.")
    m, its = run["model"], run["iterations"]
    kw = _model_parts(m)
    title = f"Multiple shooting with {run['arcs']} arcs, {kw['p1']}–{kw['p2']}"
    kw.update(title=title, X=its[0]["X"], T=its[0]["T"])
    halo = f'''# {title}, with the Halo library
from halo import cr3bp
from halo.cr3bp_advanced import multiple_shooting_steps

out = multiple_shooting_steps({run["system"]!r}, {run["family"]!r}, arcs={run["arcs"]}, error_km={run["error_km"]!r})
for it in out["iterations"]:
    print(it["k"], it["residual"], it["gap_km"])                        # X, T, gaps, phi, J and step are there too
last, m = out["iterations"][-1], out["model"]
print(f"first_error = {{out['iterations'][0]['residual']:.10f}}")
print(f"iterations = {{last['k']}}")
print(f"period_days = {{last['T'] * m.tstar / 86400:.8f}}")
print(f"jacobi_constant = {{m.jacobi(last['X'][0]):.10f}}")
'''
    days = its[-1]["T"] * m.tstar / DAY
    expect = dict(first_error=(its[0]["residual"], 1e-8), iterations=(len(its) - 1, 1), period_days=(days, 1e-6 * days),
                  jacobi_constant=(float(m.jacobi(its[-1]["X"][0])), 1e-7))
    return Code(title, fill(T.SHOOT_PY, model=T.CR3BP_PY, **kw), fill(T.SHOOT_M, True, model=T.CR3BP_M, **kw), halo, expect=expect)


def torus(tab):
    """The torus on the page, from the periodic orbit."""
    from .. import tori
    r = tab._r
    if r is None:
        raise NothingToShow("Press “Compute the torus” first.")
    c, po = r["circle"], r["orbit"]
    m = po.model
    d = c.U[:, :3] - c.U[:, :3].mean(0)
    kw = _model_parts(m)
    title = f"Quasi-periodic orbits around a periodic orbit, {kw['p1']}–{kw['p2']}"
    kw.update(title=title, x0=po.x0, T0=float(po.period), alpha=float(r["alpha"]), N=int(c.N), M=int(r["circles"].shape[0]), steps=6,
              size_km=float(np.sqrt(np.mean(np.sum(d * d, 1))) * m.lstar))
    asked = f"{r['found_km']!r} / m.lstar, mode={r['mode']!r}"                # the size of the linear motion, as on the page
    find = {"gmos": f"circle, circles, history = tori.torus_about(orbit, {asked})",
            "surface": f"grid, history = tori.surface_about(orbit, {asked})\ncircle, circles = grid.circles(8)",
            "phased": f"theta = np.radians({[round(float(q), 9) for q in np.degrees(r['theta'])]!r})\ncircle, circles, history, info = tori.phased_about(orbit, {asked}, theta=theta)"}[r["method"]]
    state = "x, y, z = circle.U[0, :3] * m.lstar                             # the state at the angles theta\nprint(f\"x_km = {x:.4f}\\ny_km = {y:.4f}\\nz_km = {z:.4f}\")\n" if r["method"] == "phased" else ""
    halo = f'''# {title}, with the Halo library
import numpy as np
from halo import tori
from halo.cr3bp import PeriodicOrbit
from halo.models import CR3BP

m = CR3BP.system({"-".join(q.lower().replace("_barycenter", "") for q in m.primaries)!r})
orbit = PeriodicOrbit(m, np.array({[float(q) for q in po.x0]!r}), {float(po.period)!r})
alpha, w = tori.center_mode(orbit, {r["mode"]!r})
{find}
print(f"revolution_days = {{circle.T * m.tstar / 86400:.8f}}")
print(f"periodic_orbit_days = {{orbit.period * m.tstar / 86400:.8f}}")
print(f"alpha_deg = {{np.degrees(alpha):.6f}}")
print(f"rho_deg = {{np.degrees(circle.rho):.6f}}")
print(f"size_km = {{{"info['base']" if r["method"] == "phased" else "circle"}.amplitude * m.lstar:.4f}}")
{state}surface, path, crossings = tori.torus_picture(circle, circles)          # to draw them
'''
    day, size = m.tstar / DAY, r["size_km"]
    expect = dict(revolution_days=(c.T * day, 1e-4 * c.T * day), periodic_orbit_days=(po.period * day, 1e-9 * po.period * day), alpha_deg=(np.degrees(r["alpha"]), 1e-3),
                  rho_deg=(np.degrees(c.rho), 0.02), size_km=(size, 0.01 * size))
    if r["method"] == "surface":
        u = r["grid"][0][:, :3]                                  # the largest distance among the points of the script
        expect["size_km"] = (float(np.linalg.norm(u - u.mean(0), axis=1).max() * m.lstar), 0.01 * size)
        kw.update(N0=int(r["grid"].shape[0]), N1=int(r["grid"].shape[1]))
        return Code(title, fill(TT.SURFACE_PY, model=T.CR3BP_PY, **kw), fill(TT.SURFACE_M, True, model=T.CR3BP_M, **kw), halo, expect=expect)
    if r["method"] == "phased":
        ref, info, w = r["info"]["reference"], r["info"], tori.center_mode(po, r["mode"])[1]
        d = ref.U[:, :3] - ref.U[:, :3].mean(0)
        kw.update(size_km=float(np.sqrt(np.mean(np.sum(d * d, 1))) * m.lstar), w1=float(c.rho / c.T), wr=np.real(w), wi=np.imag(w),
                  theta0=float(np.degrees(r["theta"][0])), theta1=float(np.degrees(r["theta"][1])))
        rates_ = info["rates"]
        del expect["size_km"]                                    # the scripts print the state at the two angles instead
        for name, q in zip(("x_km", "y_km", "z_km"), c.U[0, :3]):
            expect[name] = (float(q * m.lstar), 0.5)
        expect.update(dT_dw1=(float(rates_[1]), 1e-4 * abs(float(rates_[1])) + 1e-5), drho_dw1=(float(rates_[2]), 1e-4 * abs(float(rates_[2])) + 1e-5))
        return Code(title, fill(TT.PHASED_PY, model=T.CR3BP_PY, **kw), fill(TT.PHASED_M, True, model=T.CR3BP_M, **kw), halo, expect=expect)
    return Code(title, fill(T.TORUS_PY, model=T.CR3BP_PY, **kw), fill(T.TORUS_M, True, model=T.CR3BP_M, **kw), halo, expect=expect)


def frames(page):
    """The rotation on the page, from its angles to the new components."""
    from .. import rotations as R
    if page.tabs.shown() is not page.lesson_tab:
        raise NothingToShow("The code belongs to the tab “Change of axes”.")
    if page.case().key == "date":
        return _synodic_frames(page)
    if page.case().key == "em_se":
        return _circular_frames(page)
    case, seq, ang, r, v = page.case(), page.sequence(), page.angles(), page.vector(), page.velocity()
    plain = {**R.WORDS}
    names = [plain.get(t.name, t.name) for t in seq.turns]
    full = [{0: n if t.sign > 0 else f"-{n}", 90: f"90 + {n}", -90: f"90 - {n}"}[t.offset] for t, n in zip(seq.turns, names)]
    title = f"{case.title.replace('→', 'to')}, by rotations"

    def script(text, vel, ml):
        c, end, rad = ("%", ";", "deg2rad") if ml else ("#", "", "np.radians")
        angles = "\n".join(f"{n} = {_num(np.degrees(a), ml)}{end}" + (f"    {c} {t.what}" if t.what else "") for n, a, t in zip(names, ang, seq.turns))
        product = (" * " if ml else " @ ").join(f"R{t.axis}({rad}({f}))" for t, f in reversed(list(zip(seq.turns, full))))
        kw = dict(title=title, angles=angles, product=product, vector=r, old=case.names[0], new=case.names[1])
        more = fill(vel, ml, rate=case.rate, vel=v) if case.rate is not None else ""
        if case.key == "rotating":
            more += fill(T.FRAMES_SYN_M if ml else T.FRAMES_SYN_PY, ml, mu=m.mu, lu=m.lstar, tu=m.tstar)
        return fill(text, ml, velocity=more, **kw)
    from ..models import CR3BP
    m = CR3BP.system("earth-moon")
    C = seq.matrix(ang)
    new = C @ r
    size = max(1.0, np.abs(r).max())
    expect = dict(zip(("x_new", "y_new", "z_new"), ((q, 1e-9 * size + 1e-9) for q in new)))
    expect.update(determinant=(1.0, 1e-9), angle_deg=(np.degrees(R.axis_angle(C)[1]), 1e-5))
    if case.rate is not None:
        w = R.state_matrix(C, [0.0, 0.0, case.rate])[3:] @ np.r_[r, v]
        expect.update(zip(("vx_new", "vy_new", "vz_new"), ((q, 2e-9) for q in w)))
        if case.key == "rotating":
            x = np.r_[(new - [m.mu * m.lstar, 0, 0]) / m.lstar, w * m.tstar / m.lstar]
            expect.update(zip(("x_syn", "y_syn", "z_syn", "vx_syn", "vy_syn", "vz_syn"), ((q, 1e-10) for q in x)))
    halo = f'''# {title}, with the Halo library
import numpy as np
from halo import rotations as R

{"seq = R.Sequence.of(" + repr("".join(str(t.axis) for t in seq.turns)) + ", ['alpha', 'beta', 'gamma'])" if case.key == "euler" else f"seq = R.Sequence(R.case({case.key!r}).turns)"}
angles = np.radians({[float(q) for q in np.round(np.degrees(ang), 10)]})
C = seq.matrix(angles)
print(C)
print(seq.expressions())                                 # the elements in terms of the angles
print("new components:", C @ np.array({r.tolist()}))
print("axis and angle:", R.axis_angle(C), " quaternion:", R.quaternion(C))
for order in R.EULER_SEQUENCES:
    print(order, np.degrees(R.euler_angles(C, order)[:3]))
'''
    return Code(title, script(T.FRAMES_PY, T.FRAMES_VEL_PY, False), script(T.FRAMES_M, T.FRAMES_VEL_M, True), halo, expect)


NEW = ("x_new", "y_new", "z_new", "vx_new", "vy_new", "vz_new")


def _circular_frames(page):
    """Earth–Moon to Sun–Earth in two circular problems."""
    from .. import synodic
    k, th, x = synodic.circular(), float(page.angles()[0]), np.r_[page.vector(), page.velocity()]
    title = "Earth–Moon synodic to Sun–Earth synodic, circular orbits"
    kw = dict(title=title, l1=k.l1, t1=k.t1, l2=k.l2, t2=k.t2, mu2=k.mu2, theta=round(float(np.degrees(th)), 10), position=x[:3], velocity=x[3:])
    halo = f'''# {title}, with the Halo library
import numpy as np
from halo import synodic

two = synodic.circular("earth-moon", "sun-earth")
x = np.array({x.tolist()})
theta = np.radians({kw["theta"]})
new = two.forward(x, theta)
print(new)
print("back again:", two.back(new, theta))
'''
    return Code(title, fill(T.CIRCULAR_PY, **kw), fill(T.CIRCULAR_M, True, **kw), halo, {n: (q, 1e-10) for n, q in zip(NEW, k.forward(x, th))})


def _synodic_frames(page):
    """From one frame to another on the date of the page, with the vectors of the bodies written into the script."""
    return _frame_change(page.conversion(), page.date.date().toString("yyyy-MM-dd"), clock=", 00:00 UTC")


def _frame_change(c, date, halo=None, title=None, clock=""):
    """Scripts for one state taken from one frame to another: `c` is a `synodic.Conversion`."""
    title = title or f"{c.old.name} to {c.new.name}"

    def script(ml):
        pick = lambda name: getattr(T, f"SYNODIC_{name}_{'M' if ml else 'PY'}")  # noqa: E731
        pair = lambda f, a, first: dict(name=f.name, R=a.R, V=a.V, A=a.A, mu=a.mu, first=first, axes=c.axes, centre=_name(c.centre), state=c.state)  # noqa: E731
        s = fill(pick("OUT"), ml, **pair(c.old, c.a, c.first_a)) if c.old.synodic else fill(pick("START"), ml, axes=c.axes, centre=_name(c.centre), state=c.state)
        if c.new.synodic:
            s += fill(pick("IN"), ml, **pair(c.new, c.b, c.first_b))
        elif not c.old.synodic:
            from ..rotations import OBLIQUITY
            turn = 0.0 if c.old.axes == c.new.axes else float(np.degrees(OBLIQUITY)) * (1 if c.new.axes == "ECLIPJ2000" else -1)
            s += fill(pick("INERTIAL"), ml, name=_name(c.new.centre), first=c.first_b, angle=turn)
        return fill(T.SYNODIC_M if ml else T.SYNODIC_PY, ml, title=title, date=date + clock, steps=s)
    size = np.repeat([max(1.0, np.abs(c.result[:3]).max()), max(1.0, np.abs(c.result[3:]).max())], 3)
    halo = halo or f'''# {title}, with the Halo library
from halo import spice, synodic

et = spice.utc2et("{date}")
c = synodic.conversion({c.state.tolist()}, et, "{c.old.key}", "{c.new.key}")
print(c.result)                                          # synodic frames: LU, LU/TU; inertial frames: km, km/s
print(c.C)                                               # direction cosine matrix from the old to the new axes
print("back again:", synodic.convert(c.result, et, "{c.new.key}", "{c.old.key}"))
print("all frames:", list(synodic.FRAMES))
'''
    return Code(title, script(False), script(True), halo, {n: (q, 1e-9 * s) for n, q, s in zip(NEW, c.result, size)})


def cyclers(page):
    h = page.hit
    if h is None:
        raise NothingToShow("Press “Search cyclers” first; the code is for the orbit you select in the table.")
    m = h["model"]
    if page.tabs.shown() is page.eph:
        r = page.eph.r
        if r is None:
            raise NothingToShow("Press “Correct in the ephemeris model” first; the code is for the trajectory it finds.")
        return _corrected_flight(into_ephemeris(page, r, f"{h['label']}{'' if ' of ' in h['label'] else f' of {_name(m.primaries[0])}–{_name(m.primaries[1])}'} in the ephemeris model"), r)
    sym, po = h.get("sym"), h.get("po")
    x0, T_ = (sym.state, sym.period) if sym is not None else (po.x0, po.period)
    c = periodic_orbit(m, x0, T_, f"Periodic orbit {h['label']}, {_name(m.primaries[0])}–{_name(m.primaries[1])}", n_plot=4000)
    return _synodic_flight(c, m, x0, T_, _start(page))


def connections(page):
    lr = page._last_res
    if not lr:
        raise NothingToShow("Press “Find connections” first; the code is for the connection you select.")
    name, kw_ = lr["job"]                                    # the search that gave this result, not the settings of now
    module, function = {"connections_search": ("manifold_links", "search"), "connections_two_systems": ("manifold_links", "search_systems"),
                        "connections_klmr_benchmark": ("workflows", "connections_klmr_benchmark")}[name]
    halo = _call_library(module, function, kw_, "Connections between periodic orbits", extra='''
r = out["res"]
if r["found"]:
    print(f"{(r['tof_a'] + r['tof_b']) / 86400:.3f} days, manoeuvre {r['dv'] * 1000:.3f} m/s, {r['r_patch']:.0f} km from {r['body'].title()}")
else:
    print(r["message"])
''' if name == "connections_two_systems" else '''
for c in out["res"]["connections"]:
    m = out["po_a"].model
    print(f"{c.tof * m.tstar / 86400:.3f} days, manoeuvre {c.dv * 1000:.3f} m/s")
''')
    if lr["kind"] == "two systems":
        return Code("Connection between two systems", halo=halo,
                    note="Two different three-body systems are joined here. This is long to write out, so there is only the version that uses the Halo library.")
    if not lr["res"]["connections"]:
        raise NothingToShow("No connection was found, so there is nothing to write as code.")
    i = lr["ids"].index(page._selected_id) if page._selected_id in lr["ids"] else 0
    return connection(lr, i, halo)


def connection(lr, i, halo):
    """Scripts for connection number i of a search in one system (dict with res, po_a, po_b, model, names)."""
    c, m, res = lr["res"]["connections"][i], lr["model"], lr["res"]
    from .. import cr3bp
    A, B = lr["po_a"], lr["po_b"]
    sa = cr3bp._seed(A, c.tau_a, False, c.eps, c.sign_a)
    sb = cr3bp._seed(B, c.tau_b, True, c.eps, c.sign_b)

    def side(po, tau, s):
        x = po.x0 if tau == 0 else cr3bp.propagate(m, po.x0, 0.0, tau).xf
        d = (s - x)[:3]
        return np.round(d / np.linalg.norm(d), 1)
    idx, comp, val = res["section"]["index"], list(res["section"]["comp"]), res["section"]["value"]
    names = ["x", "y", "z", "vx", "vy", "vz"]
    unequal = res["unequal"]
    if unequal:
        comp = comp[:1]
    kw = _model_parts(m)
    homo = res["kind"] == "homoclinic"
    kw.update(title=f"{res['kind'].title()} connection, {lr['names'][0]}" + ("" if homo else f" to {lr['names'][1]}") + f", {kw['p1']}–{kw['p2']}",
              second="the same orbit" if homo else "the other", xa=A.x0, ta=A.period, xb=B.x0, tb=B.period, eps_km=c.eps * m.lstar,
              x0=np.round([c.tau_a, c.t_a, c.tau_b, c.t_b], 6), side_a=side(A, c.tau_a, sa), side_b=side(B, c.tau_b, sb))
    where = "x = 1 - mu" if idx == 0 else "y = 0"
    what = " and ".join(names[k] for k in comp)
    py = fill(T.CONNECT_PY, model=T.CR3BP_PY, section_name=f"{where}: there {what} must agree", idx=idx, val="(1 - mu)" if idx == 0 else "0",
              conds="".join(f", A[{k}] - B[{k}]" for k in comp), free=[1, 2, 3] if unequal else [0, 1, 2, 3],
              free_note="      # the time along A stays: the orbits have different energies and need a manoeuvre" if unequal else "", **kw)
    ml = fill(T.CONNECT_M, True, model=T.CR3BP_M, section_name=f"{where}: there {what} must agree", idx=idx + 1, val="(1 - mu)" if idx == 0 else "0",
              conds="".join(f"; E({k + 1}, 1) - E({k + 1}, 2)" for k in comp), free=[2, 3, 4] if unequal else [1, 2, 3, 4],
              free_note="      % the time along A stays: the orbits have different energies and need a manoeuvre" if unequal else "", **kw)
    expect = dict(jacobi_constant_A=(A.jacobi, 1e-7), jacobi_constant_B=(B.jacobi, 1e-7),
                  time_of_flight_days=(c.tof * m.tstar / DAY, 1e-3 * c.tof * m.tstar / DAY), manoeuvre_m_s=(c.dv * 1e3, max(0.05, 2e-3 * c.dv * 1e3)))
    return Code(kw["title"], py, ml, halo, expect)


def fidelity(page):
    r = page._last
    if not r:
        raise NothingToShow("Press “Compare the models” first.")
    from .. import spice
    from ..ephemeris_system import time_unit
    from ..models import BCP, CR3BP
    m, ang, res = r["model"], r["angles"], r["results"]
    job = page._jobs["fidelity_compare_job"]["kw"]
    halo = _call_library("fidelity", "compare_models", {k: v for k, v in job.items() if k != "progress"}, "Model comparison", extra='''
for name, q in out["results"].items():
    if q["ok"]:
        print(f"{q['short']}: at most {q['max_dr_km']:.3f} km from the reference")
''')
    b = BCP.system(r["system"], eps=job.get("eps_bcr4bp", 1.0))
    ref = r["reference"] if r["reference"] in ("cr3bp", "er3bp", "bcr4bp") else "cr3bp"
    kw = _model_parts(CR3BP.system(r["system"]))
    kw.update(title=f"How much the model matters, {kw['p1']}–{kw['p2']}", tstar=time_unit(m), x0=np.asarray(job["x0_syn"], float), days=r["duration_days"], n=len(r["tau_grid"]),
              e=ang["e_used"], nu0=ang["nu0_deg"], th0=ang["theta_s0_deg"], fourth=_name(b.fourth_body) if b.fourth_body != "SUN" else "the Sun",
              ms=b.ms * b.eps, as_=b.a_s, ws=b.omega_s, ref=ref, ref_up=ref.upper(), ref_name=f"the {ref.upper()}")
    note, expect = "", {}
    if r["mode"] == "transition":
        note = "On the page the trajectory is corrected in every model so that it remains close to that of the CR3BP. The scripts propagate the same initial state without this correction, and their distances are therefore larger."
    elif r["reference"] == ref:
        expect = {f"{k}_largest_separation_km": (res[k]["max_dr_km"], max(1e-3 * res[k]["max_dr_km"], 0.01))
                  for k in ("cr3bp", "er3bp", "bcr4bp") if k != ref and k in res and res[k]["ok"]}
    if any(k in res for k in ("de440", "de440_hifi", "kepler")):
        note += (" " if note else "") + "The models with the JPL ephemeris need its data files: they are in the version that uses Halo."
    code = Code(kw["title"], fill(T.FIDELITY_PY, **kw), fill(T.FIDELITY_M, True, **kw), halo, expect=expect, note=note)
    et0 = float(spice.utc2et(r["epoch_utc"]))
    return _synodic_flight(code, m, kw["x0"], r["duration_days"] * DAY / m.tstar, et0)


def _solve_arc(r1, r2, tof, v1_ref, mu):
    """(turns, branch) of the Lambert solution that leaves with v1_ref, from the function the script contains."""
    ns = {}
    exec("import numpy as np\nfrom scipy.optimize import brentq, minimize_scalar\n" + T.LAMBERT_PY, ns)  # noqa: S102 (our own text)
    best = None
    for turns, branch in ((0, 1), (1, 1), (1, 2), (2, 1), (2, 2)):
        try:
            v1, _ = ns["lambert"](np.asarray(r1), np.asarray(r2), tof, mu, turns, branch)
        except (ValueError, FloatingPointError):
            continue
        gap = float(np.linalg.norm(v1 - v1_ref))
        if best is None or gap < best[0]:
            best = (gap, turns, branch)
    return best


def interplanetary(page):
    if page.tabs.currentWidget() is page.lesson:
        return _gravity_assist(page.lesson)
    sol = page.selected()
    if sol is None:
        raise NothingToShow("Press “Design trajectory” first; the code is for the solution you select in the table.")
    if page.result.get("mode") == "moon":
        return _to_moon(page, sol)
    if sol.get("mission") == "sample return":
        return Code("Sample return", halo=_job_halo(page), note="For the two-way mission there is only the version that uses the Halo library.")
    from .common import nm
    nodes, mu = sol["nodes"], K.GM["SUN"]
    r = [np.asarray(q["r_planet"], float) for q in nodes]
    ep = [q["mjd"] for q in nodes]
    dsm = {d["leg"]: d for d in sol["dsm"] if d["dv"] > 5e-4}
    arcs, first, last, py_arcs, worst = [], [0] * len(nodes), [0] * len(nodes), [], 0.0
    for k in range(len(nodes) - 1):
        pts = [(ep[k], r[k], None)]
        if k in dsm:
            pts.append((dsm[k]["mjd"], np.asarray(dsm[k]["r"], float), k))
        pts.append((ep[k + 1], r[k + 1], None))
        first[k] = len(arcs)
        leg = [a for a in sol["arcs"] if a["leg"] == k]
        for q, (p, s) in enumerate(zip(pts[:-1], pts[1:])):
            v_ref = leg[min(q, len(leg) - 1)]["x"][0, 3:]
            got = _solve_arc(p[1], s[1], (s[0] - p[0]) * DAY, v_ref, mu)
            if got is None:
                raise NothingToShow("This solution has an arc that the short Lambert solver of the script does not cover.")
            worst = max(worst, got[0])
            arcs.append((p[1], s[1], s[0] - p[0], got[1], got[2]))
            a = f"bodies[{k}][1]" if q == 0 else _val(np.round(p[1], 3), False)
            b = f"bodies[{k + 1}][1]" if q == len(pts) - 2 else _val(np.round(s[1], 3), False)
            py_arcs.append(f"    ({a}, {b}, {_num(s[0] - p[0], False)}, {got[1]}, {got[2]}),")
        last[k + 1] = len(arcs) - 1
    last[0], first[-1] = 0, len(arcs) - 1
    fly = [q for q in nodes if q["kind"] == "flyby"]
    spec = page.spec
    tgt = nodes[-1]
    if spec.arrival == "orbit":
        from ..mga import Body
        mub = Body.planet(spec.target).mu
        ap = (f"mu_body, rp, e = {_num(mub, False)}, {_num(spec.rp_target, False)}, {_num(spec.e_target, False)}    # GM, periapsis radius [km] and eccentricity of the orbit\n"
              "onboard += np.sqrt(v_arr**2 + 2 * mu_body / rp) - np.sqrt(mu_body * (1 + e) / rp)        # capture burn at the periapsis")
        am = (f"mu_body = {_num(mub, True)};  rp = {_num(spec.rp_target, True)};  e = {_num(spec.e_target, True)};    % GM, periapsis radius [km] and eccentricity of the orbit\n"
              "onboard = onboard + sqrt(v_arr^2 + 2*mu_body/rp) - sqrt(mu_body*(1 + e)/rp);        % capture burn at the periapsis")
    elif spec.arrival == "rendezvous":
        ap, am = "onboard += v_arr                                  # rendezvous: match the velocity of the target", "onboard = onboard + v_arr;                        % rendezvous: match the velocity of the target"
    else:
        ap, am = "# flyby: no manoeuvre at the arrival", "% flyby: no manoeuvre at the arrival"
    joints = [first[k] for k in dsm]
    if joints:
        dp = f"for k in {joints}:\n    dv = np.linalg.norm(velocities[k + 1][0] - velocities[k][1])\n    onboard += dv\n    print(f\"deep_space_manoeuvre_km_s = {{dv:.5f}}\")\n".replace("{{", "{").replace("}}", "}")
        dm = f"for k = {_val([j + 1 for j in joints], True)}\n    dv = norm(v1(:, k+1) - v2(:, k));\n    onboard = onboard + dv;\n    fprintf('deep_space_manoeuvre_km_s = %.5f\\n', dv);\nend\n"
    else:
        dp, dm = "# none in this solution\n", "% none in this solution\n"
    lp = lm = ""
    if sol["encoding"] == "mga":                            # the launcher gives a limited excess speed; the page counts what is above it as a manoeuvre
        free = sol["launch_vinf"] - nodes[0]["dv"] if nodes[0]["dv"] > 0 else spec.vinf_max
        lp = f"\nallowance = {_num(round(free, 6), False)}      # excess speed that the launcher gives [km/s]; the spacecraft adds what is above it\nonboard += max(0.0, np.linalg.norm(v_inf) - allowance)"
        lm = f"\nallowance = {_num(round(free, 6), True)};      % excess speed that the launcher gives [km/s]; the spacecraft adds what is above it\nonboard = onboard + max(0, norm(v_inf) - allowance);"
    names = [nm(q["body"]) for q in nodes]
    title = " – ".join(names) + f", launch {nodes[0]['date'][:10]}"
    note_d = " or places of a manoeuvre" if joints else ""
    kw = dict(title=title, mu_sun=mu, or_dsm=note_d)
    bodies = "\n".join(f"    ({n!r}, np.array({_val(q['r_planet'], False)}),\n     np.array({_val(q['v_planet'], False)})),      # {q['date'][:10]}"
                       for n, q in zip(names, nodes))
    py = fill(T.TRANSFER_PY, lambert=T.LAMBERT_PY, bodies=bodies, arcs="\n".join(py_arcs), first=str(first), last=str(last), launch=lp, dsm=dp, arrival=ap,
              flybys="[" + ", ".join(f"({_name(q['body'])!r}, {_num(q['mu'], False)}, {_num(q['radius'], False)}, {_num(q['safe_radius'], False)})" for q in fly) + "]", **kw)
    M = np.array([[*a[0], *a[1], a[2], a[3], a[4]] for a in arcs])
    ml = fill(T.TRANSFER_M, True, lambert=T.LAMBERT_M, names="[" + ", ".join(f'"{n}"' for n in names) + "]",
              r_body=np.array(r), v_body=np.array([q["v_planet"] for q in nodes]), arcs=M, first=[q + 1 for q in first], last=[q + 1 for q in last],
              launch=lm, dsm=dm, arrival=am, mu_flyby="[" + ", ".join(_num(q["mu"], True) for q in fly) + "]",
              rad_flyby="[" + ", ".join(_num(q["radius"], True) for q in fly) + "]", low_flyby="[" + ", ".join(_num(q["safe_radius"], True) for q in fly) + "]", **kw)
    expect = dict(C3_km2_s2=(sol["c3"], 0.02 + 2e-3 * sol["c3"]), onboard_dv_km_s=(sol["dv_total"], 0.005 + 2e-3 * sol["dv_total"]),
                  arrival_v_inf_km_s=(tgt["vinf_in"], 0.005 + 1e-3 * tgt["vinf_in"]))
    for k, q in enumerate(fly, 1):
        expect[f"flyby_{k}_altitude_km"] = (q["altitude"], max(20.0, 0.01 * q["rp"]))
    code = Code(title, py, ml, _job_halo(page), expect=expect, note=
                "The scripts take the dates and the places of the bodies from the page and solve the conics between them. The version that uses Halo also searches for the dates.")
    import spiceypy as sp
    R = np.asarray(sp.pxform("ECLIPJ2000", "J2000", 0.0))
    seg = sol["arcs"]
    et0 = float(seg[0]["et"][0])
    burns = [((float(b["et"][0]) - et0) / DAY, R @ (b["x"][0, 3:] - a["x"][-1, 3:])) for a, b in zip(seg[:-1], seg[1:])]
    return with_gmat(code, center="SUN", x0=np.r_[R @ seg[0]["x"][0, :3], R @ seg[0]["x"][0, 3:]], et0=et0, days=(float(seg[-1]["et"][-1]) - et0) / DAY,
                     burns=burns, gm={"SUN": mu}, notes=(
        "Patched conics: only the Sun pulls. The flight starts at the first planet with the velocity it has after leaving it.",
        "Each burn is a flyby or a deep-space manoeuvre: the change of the velocity about the Sun, all at once."))


def _to_moon(page, sol):
    from .. import moon_transfer as M
    from .. import spice
    if not sol["integrated"] or sol["states"] is None:
        raise NothingToShow("This transfer was not integrated, so there is no path to write as code.")
    et = float(sol["path_et"][0])
    best = sol["best"]
    kw = dict(title=f"To the Moon, launch {sol['launch']}", launch=sol["launch"] + " UTC", mu_e=M.MU_E, mu_m=M.MU_M, mu_s=K.GM["SUN"], R_e=M.R_E, R_m=M.R_M,
              sc=np.asarray(sol["states"][0], float), moon=spice.state("MOON", et, "EARTH", "J2000").ravel(), sun=spice.state("SUN", et, "EARTH", "J2000").ravel())
    days = (sol["path_et"][-1] - et) / DAY
    expect = dict(C3_km2_s2=(best["c3"], 2e-3), injection_dv_km_s=(best["dv_tli"], 1e-3), flight_time_days=(days, 2e-3),
                  altitude_over_moon_km=(best["h_moon"], 15.0), capture_dv_km_s=(best["dv_loi"], 5e-3))
    code = Code(kw["title"], fill(T.MOON_PY, **kw), fill(T.MOON_M, True, **kw), _job_halo(page), expect=expect, note=
                "The scripts let the Moon and the Sun move under gravity alone from their places at launch. Against the JPL ephemeris on the page the altitude over the Moon differs by a few kilometres.")
    x0 = kw["sc"].copy()
    v = x0[3:] / np.linalg.norm(x0[3:])
    dv = best["dv_tli"] * v
    x0[3:] -= dv
    return with_gmat(code, center="EARTH", x0=x0, et0=et, days=days, bodies=("MOON", "SUN"), burns=[(0.0, dv)], step=600.0, notes=(
        "Starts on the circular parking orbit. Burn1 is the injection towards the Moon; the flight ends at the lowest point over the Moon.",
        OTHER_EPHEMERIS))


def _gravity_assist(tab):
    b, c = tab._b, tab.case()
    if b is None:
        raise NothingToShow("Open the tab Gravity assist first.")
    th = float(np.degrees(b["theta"])) % 360
    kw = dict(title=c["name"], mu_sun=K.GM["SUN"], mu=b["mu"], R=b["R"], r_planet=b["r_planet"], v_planet=b["v_planet"], vinf_in=b["vinf_in"], altitude=b["altitude"], theta=th)
    o = b["after"]
    expect = dict(turn_deg=(np.degrees(b["turn"]), 1e-5), B_km=(b["b"], 1e-3), B_impact_km=(b["b_impact"], 1e-3), B_dot_T_km=(b["B"] @ b["T"], 1e-3),
                  B_dot_R_km=(b["B"] @ b["Rh"], 1e-3), energy_change_km2_s2=(b["dE"], 1e-5), a_after_au=(o["a"] / K.AU, 1e-6), e_after=(o["e"], 1e-7), i_after_deg=(o["i"], 1e-5))
    halo = f'''# {c["name"]}, with the Halo library
import numpy as np
from halo import flyby_steps as F

b = F.build({b["planet"]!r}, r_planet={_val(b["r_planet"], False)}, v_planet={_val(b["v_planet"], False)},
            vinf_in={_val(b["vinf_in"], False)}, altitude={_num(b["altitude"], False)}, theta=np.radians({th!r}))
print(f"turn_deg = {{np.degrees(b['turn']):.6f}}")
print(f"energy_change_km2_s2 = {{b['dE']:.6f}}")
print("orbit after:", {{k: float(v) for k, v in b["after"].items() if np.ndim(v) == 0}})
print("resonances (planet, spacecraft, theta):", [(p, q, round(float(np.degrees(t)), 2)) for p, q, t in b["resonances"]])
'''
    return Code(c["name"], fill(T.GRAVITY_PY, **kw), fill(T.GRAVITY_M, True, **kw), halo, expect)


def integrators(page):
    from .. import steppers as S
    p = page.problem
    if p is None:
        raise NothingToShow("Open the page first.")
    n, cost = min(page.revs.value(), 100), page.cost.value()              # loops in Python are slow
    title = f"{p.name}: {n} revolutions"
    kw = dict(title=title, gm1=p.gm1, gm2=p.gm2, w=p.w, x0=p.x0, period=p.period, revs=n, evals=cost, per_rev=[max(1, round(cost / q)) for q in (1, 3, 4)])
    expect = {}
    for k in ("leapfrog", "yoshida4", "rk4"):
        r = S.run(p, k, n, cost)
        e = float(r.energy_error.max()) if len(r.x) and not r.failed else 0.0
        if 1e-13 < e < 1e-2:                                                # not the rounding, and not a lost orbit
            expect[f"{k}_energy_error"] = (e, 1e-3 * e + 1e-14)
    halo = f'''# {title}, with the Halo library
from halo import steppers as S

p = S.Problem({p.name!r}, {_num(p.gm1, False)}, {_num(p.gm2, False)}, {_num(p.w, False)}, x0=S.np.array({_val(p.x0, False)}), period={_num(p.period, False)}, system={p.system!r})
for key, m in S.METHODS.items():
    r = S.run(p, key, revolutions={n}, evaluations={cost})
    if not r.failed:
        print(f"{{m.name:28}} energy {{r.energy_error.max():.2e}}   position {{S.position_error(p, r)[-1]:.2e}}   {{1e3 * r.seconds:.1f}} ms")
'''
    return Code(title, fill(T.INTEGRATORS_PY, **kw), fill(T.INTEGRATORS_M, True, **kw), halo, expect, note=
                "The scripts follow at most 100 revolutions, because loops in Python and MATLAB are slow." if page.revs.value() > 100 else "")


def poincare(page):
    from .. import poincare as P
    from .common import system_label
    c, key = page.chosen, page.key()
    if c is None or c["key"] != key:
        raise NothingToShow("Wait for the map, or click a point on it.")
    m, (system, C, kind) = page.model(), key
    x0 = np.asarray(c["x0"], float)[[0, 1, 3, 4]]
    what = f"{c['resonant'][0]}:{c['resonant'][1]} resonant orbit" if c["resonant"] else "orbit on a Poincaré map"
    title = f"{system_label(system)}: {what}"
    kw = dict(title=title, mu=m.mu, day=m.tstar / DAY, C=C, section=kind, x0=x0, period=float(c["period"] or 0.0))
    U, V, T_, _ = P.follow(m, kind, np.asarray(c["x0"])[None], 7, tol=1e-13)
    late = np.flatnonzero(T_[0] > 1e-3)
    expect = {}
    if len(late) >= 5:
        k = late[4]
        if abs(abs(U[0][k]) - 180.0) > 1e-3 or kind != "periapsis":             # at 180° the sign is a matter of rounding
            expect["coordinate_1_of_point_5"] = (float(U[0][k]), 2e-4 if kind == "periapsis" else 1e-5)
        expect["coordinate_2_of_point_5"] = (float(V[0][k]), 1e-5)
    if c["period"]:
        nu = c["nu"]
        expect.update(period_days=(c["period"] * m.tstar / DAY, 1e-6), stability_index=(nu, 1e-5 * max(1.0, abs(nu))))
    pq = c["resonant"] or (3, 1)
    halo = f'''# {title}, with the Halo library
import numpy as np
from halo import poincare as P
from halo.models import CR3BP

m = CR3BP.system({system!r})
pm = P.compute(m, {C!r}, {kind!r}, orbits={page.orbits.value()}, crossings={page.crossings.value()})
print(f"{{pm.regular.sum()}} of {{len(pm.u)}} orbits are ordered")
for o in P.resonant_orbits(m, {C!r}, {pq[0]}, {pq[1]}):
    print(f"{pq[0]}:{pq[1]} orbit, {{'stable' if o.stable else 'unstable'}}: period {{o.orbit.period * m.tstar / 86400:.4f}} days, nu = {{o.nu:.4f}}")
    if not o.stable:
        u, v = P.manifold(o, {kind!r})                    # points of its unstable manifold
u, v, t, end = P.follow(m, {kind!r}, np.array({_val(np.asarray(c["x0"], float), False)}), {page.crossings.value()})
print(len(u[0]), "points of the chosen orbit")
'''
    return Code(title, fill(T.POINCARE_PY, **kw), fill(T.POINCARE_M, True, **kw), halo, expect)


def burn_search(page):
    if not page.steps or page.problems():
        raise NothingToShow("The orbit after the burn must be larger than the first one.")
    p = page.p
    start = (page.t0.value(), page.al0.value() / 90.0)[: p.n_vars]
    last = p.search("descent", start, steps=60)[-1]
    title = f"Raising an orbit from {p.a:,.0f} to {p.a_target:,.0f} km"
    kw = dict(title=title, a=p.a, e=p.e, i=float(p.i), raan=p.raan, argp=p.argp, nu=p.nu, a2=p.a_target, free=bool(p.free), start=np.array(start, float))
    expect = dict(burn_after_periods=(last["x"][0], 1e-4), delta_v_m_s=(1e3 * last["cost"], 1e-3))
    halo = f'''# {title}, with the Halo library
from halo import burn_search as B

p = B.Problem(a={p.a!r}, e={p.e!r}, a_target={p.a_target!r}, free={bool(p.free)})
for method in B.METHODS:
    s = p.search(method, start={tuple(float(q) for q in start)!r}, steps=60)
    print(f"{{B.METHODS[method]:24}} {{len(s) - 1:3}} steps   burn after {{s[-1]['x'][0]:.4f}} periods   {{1e3 * s[-1]['cost']:.3f}} m/s")
print(f"least possible: {{1e3 * p.best()['cost']:.3f}} m/s")
'''
    return Code(title, fill(T.BURN_PY, **kw), fill(T.BURN_M, True, **kw), halo, expect,
                note="" if page.method.currentData() == "descent" else "The Python and MATLAB scripts use steepest descent, whatever the method on the page.")


def moon_tours(page):
    if page.result is None or page.result.get("method") != page.method.currentText():
        raise NothingToShow("Press “Compute” first.")
    method = page.method.currentText()
    halo = page.library_code()
    if method != "Resonance hopping":
        return Code(method, halo=halo, note="For this method there is only the version that uses the Halo library. Resonance hopping also has a full Python and MATLAB script.")
    from .. import tours
    q = page.result["inputs"]                               # those of the result, not the settings of now
    sysm = tours.MoonSystem.system(q["planet"].lower())
    moon = sysm[q["moon"]]
    kw = dict(title=f"Resonance hopping at {moon.name.title()}", planet=sysm.planet.title(), moon=moon.name.title(), mu_p=sysm.gm, R_p=sysm.radius, mu_m=moon.gm,
              R_m=moon.radius, a_m=moon.sma, vinf=q["vinf"], p0=q["start"], p1=q["target"], alt=q["alt"])
    q = tours.pump_sequence(moon, kw["vinf"], kw["p0"] * DAY, kw["p1"] * DAY, alt_min=kw["alt"], planet_radius=sysm.radius)
    expect = dict(largest_turn_deg=(np.degrees(q["max_turn"]), 1e-3), flybys=(q["flybys"], 0.1))
    if q["found"]:
        expect["total_days"] = (q["total_time"] / DAY, 1e-3)
    return Code(kw["title"], fill(T.HOPPING_PY, **kw), fill(T.HOPPING_M, True, **kw), halo, expect)


def rockets(page):
    from .. import launch_vehicles as lv
    rows = [r["spec"] for r in page._rows if len(r["spec"].curve) >= 2]
    sel = page.selected_row()
    chosen = sel["spec"].name if sel and sel["spec"] in rows else (rows[0].name if rows else "")
    c3 = page.c3_sp.value()
    def lst(v):
        return "[" + ", ".join(f"{q:g}" for q in v) + "]"
    py = ",\n".join(f"    {s.name!r}: ({lst(s.c3_km2s2)},\n        {lst(s.mass_kg)})" for s in rows)
    ml = "\n".join(f"    '{s.name}', {lst(s.c3_km2s2)}, ...\n        {lst(s.mass_kg)}" for s in rows)
    kw = dict(title="Rockets for this launch", c3=c3, dry=page.dry.value(), dv=page.dv.value(), isp=page.isp.value(), chosen=chosen)
    expect = dict(launch_mass_kg=(page.wet_mass(), 0.01))
    spec = lv.LAUNCH_VEHICLE_SPECS.get(chosen)
    if spec is not None and spec.curve[0][0] <= c3 <= spec.curve[-1][0]:
        expect["payload_kg"] = (spec.payload_at_c3(c3), 0.01)
    halo = f'''# {kw["title"]}, with the Halo library
import math
from halo import launch_vehicles as lv

launch_mass = {kw["dry"]!r} * math.exp({kw["dv"]!r} / (9.80665e-3 * {kw["isp"]!r}))
print(f"launch_mass_kg = {{launch_mass:.3f}}")
for r in lv.rank_vehicles({c3!r}, launch_mass, sc_diam_m={page.sc_diam.value()!r}, sc_height_m={page.sc_h.value()!r}):
    if r["capacity_kg"] >= launch_mass:
        print(f"{{r['name']}}: {{r['capacity_kg']:.0f}} kg, margin {{r['margin_pct']:.0f}} %, {{r['spec'].source_short}}")
'''
    return Code(kw["title"], fill(T.ROCKET_PY, rockets=py, **kw), fill(T.ROCKET_M, True, rockets=ml, **kw), halo, expect,
                "Outside its published range a curve gives no value. The page also uses the payloads quoted for low Earth orbit and for the geostationary transfer orbit.")


def atlas(page):
    import math

    from ..atlas_data import _PARENT_GM
    b = page._current
    if not b.a_km or b.parent not in _PARENT_GM:
        raise NothingToShow("The Sun has no orbit to compute here. Choose another body.")
    if not 0 <= b.e < 1:
        raise NothingToShow(f"{b.name} is on an open orbit and leaves the Solar System; the script is for closed orbits.")
    mu_p, gm = _PARENT_GM[b.parent], b.gm_km3s2
    mu = mu_p + gm                                         # both bodies fall towards each other
    per = 2 * math.pi * math.sqrt(b.a_km**3 / mu)
    v = [math.sqrt(mu / b.a_km * (1 + s * b.e) / (1 - s * b.e)) for s in (1, -1)]
    expect = dict(period_days=(per / DAY, 1e-6 * per / DAY), fastest_km_s=(v[0], 1e-5), slowest_km_s=(v[1], 1e-5))
    sp = sm = gp = gmtl = ""
    if gm > 0:
        gp = f"GM = {_num(gm, False)}               # its own GM [km^3/s^2]\n"
        gmtl = f"GM = {_num(gm, True)};              % its own GM [km^3/s^2]\n"
        sp = ('print(f"surface_gravity_m_s2 = {GM / R**2 * 1000:.6g}")\n'
              'print(f"escape_speed_m_s = {np.sqrt(2 * GM / R) * 1000:.6g}")')
        sm = ("fprintf('surface_gravity_m_s2 = %.6g\\n', GM/R^2*1000);\n"
              "fprintf('escape_speed_m_s = %.6g\\n', sqrt(2*GM/R)*1000);")
        expect.update(surface_gravity_m_s2=(gm / b.radius_km**2 * 1e3, 1e-4 * gm / b.radius_km**2 * 1e3),
                      escape_speed_m_s=(math.sqrt(2 * gm / b.radius_km) * 1e3, 1e-4 * math.sqrt(2 * gm / b.radius_km) * 1e3))
    title = f"The orbit of {b.name}"
    the = {"Sun": "the Sun", "Earth": "the Earth"}.get(b.parent, b.parent)
    kw = dict(title=title, body=b.name, parent=the, mu_p=mu_p, total=" + GM" if gm > 0 else "", why="both masses count in the relative motion" if gm > 0 else "its own mass is too small to matter", a=float(b.a_km), e=float(b.e), angles=[b.inc_deg, b.raan_deg, b.argp_deg], R=float(b.radius_km))
    halo = f'''# {title}, with the Halo library
from halo.atlas_data import ATLAS_BY_KEY
from halo import route

b = ATLAS_BY_KEY[{b.key!r}]
print(b.name, b.a_km, b.e, b.inc_deg, b.raan_deg, b.argp_deg, b.period_days)
print(route.to_body({b.key!r}))          # the page and the window for a mission to it
'''
    return Code(title, fill(T.ATLAS_PY, gm=gp, surface=sp, **kw), fill(T.ATLAS_M, True, gm=gmtl, surface=sm, **kw), halo, expect)


def missions(page):
    k = page.key()
    b, phase = page.bundle, page.phase
    if b is None:
        raise NothingToShow("There is no trajectory of this spacecraft in Halo, only its model.")
    i = b.phases.index(phase)
    halo = f'''# {b.title}: {phase.title}, with the Halo library
import numpy as np
from halo.mission_kernels import et_to_utc_str, load_mission_kernel

mission = load_mission_kernel({k!r})
print("source:", mission.source)
phase = mission.phases[{i}]                          # {phase.frame_label}
t = (phase.ets - phase.ets[0]) / 86400              # days since the first point
r, v = phase.sc_r_km, phase.sc_v_km_s               # spacecraft, from the centre of the {phase.central_body}
print(f"{{et_to_utc_str(phase.ets[0])}} to {{et_to_utc_str(phase.ets[-1])}}, {{len(t)}} points")
for e in phase.events:                              # flybys: altitude and relative speed at the closest point
    print(e["utc"], e["body"], f"{{e['alt_km']:.0f}} km" if "alt_km" in e else "", f"{{e.get('v_rel_km_s', 0):.2f}} km/s")

np.savetxt("{k}.csv", np.c_[t, r, v], delimiter=",", header="days,x_km,y_km,z_km,vx_km_s,vy_km_s,vz_km_s", comments="")

import matplotlib.pyplot as plt
ax = plt.figure().add_subplot(projection="3d")
ax.plot(*r.T, label="{b.title}")
for name, p in phase.bodies_r_km.items():
    ax.plot(*np.asarray(p).T, lw=0.7, label=name)
ax.set_aspect("equal")
ax.legend()
plt.show()
'''
    return Code(f"{b.title}: {phase.title}", halo=halo, note="The trajectory is published data, not a computation, so there is only the version that reads it with "
                "the Halo library. It also writes the points to a CSV file; in MATLAB, readtable reads that file.")


def papers(page):
    r = page.result
    if r is None:
        raise NothingToShow("The numbers of this paper are still being computed. Try again in a moment.")
    key, c = r["key"], r["code"]
    if key == "klmr":
        lr = c["connection"]
        return connection(lr, lr["index"], f'''# {page.paper().title}: Fig. 22(b), with the Halo library
from halo import manifold_links as ML
from halo.models import CR3BP

m = CR3BP(mu={float(lr["model"].mu)!r}, lstar={float(lr["model"].lstar)!r}, tstar={float(lr["model"].tstar)!r}, primaries=("SUN", "JUPITER"))
C = m.klmr_to_halo_jacobi(3.037)                     # Halo's Jacobi constant has no mu*(1 - mu)
a, b = ML.lyapunov(m, "L1", C=C), ML.lyapunov(m, "L2", C=C)
found = ML.connect(a, b, realm="secondary", n=300, max_crossings=2)
for c in found["connections"]:
    print((c.k_u, c.k_s), "y =", c.x_patch_a[1], " vy =", c.x_patch_a[4], f" flight time {{c.tof:.3f}}")
''')
    if key == "campagnola":
        from .. import endgame as E
        a, b = c["moons"]
        A, B = E.TABLE_A2[a], E.TABLE_A2[b]
        q = E.transfer_costs(A, B)
        kw = dict(title=f"Least and largest cost from {a} to {b} (Campagnola and Russell, 2010)", outer=a, inner=b, mu1=A.mu, a1=A.a, v1=A.v, r1=A.r_orbit,
                  mu2=B.mu, a2=B.a, v2=B.v, r2=B.r_orbit)
        expect = {f"{n}_km_s": (q[n], 1e-6) for n in ("escape", "begin", "end", "capture", "dv_min", "dv_max")}
        halo = f'''# {kw["title"]}, with the Halo library
from halo import endgame as E

for (outer, inner), printed in E.TABLE_1.items():
    c = E.transfer_costs(E.TABLE_A2[outer], E.TABLE_A2[inner])
    print(f"{{outer}} to {{inner}}: {{c['dv_min']:.3f}} to {{c['dv_max']:.3f}} km/s, printed {{printed[0]}} to {{printed[1]}}")
'''
        return Code(kw["title"], fill(T.ENDGAME_PY, **kw), fill(T.ENDGAME_M, True, **kw), halo, expect)
    o = c["orbit"]
    return periodic_orbit(o["model"], o["x0"], o["period"], o["title"], n_plot=4000 if key == "ross" else 1500)


def reach_orbit(page):
    """The transfer selected in the table, flown back from the orbit to the parking orbit."""
    t = page._chosen()
    if t is None:
        raise NothingToShow("Press “Find transfers” first; the code is for the transfer you select in the table.")
    from ..orbit_transfer import Home
    r, m, home, n = page._r, t.orbit.model, Home(t.orbit.model), t.notes
    kw, the = _model_parts(m), "the Earth" if Home(t.orbit.model).name == "EARTH" else _name(Home(t.orbit.model).name)
    title = f"From a parking orbit to {'an' if r['target'][:1] in 'LN' else 'the'} {r['target']}"
    names = {"Arrival": "arrival", "Onto the manifold": "arrival", "Flyby": "near_the_moon"}
    after = t.burns[1:]                                          # in time; the first of them follows the departure
    rows = [(names[b["name"]], np.round(1e3 * b["dv"], 6), None if k == 0 else b["day"] - after[k - 1]["day"]) for k, b in enumerate(after)][::-1]
    side = np.round(_unit((n["reached"] - n["on_orbit"])[:3]), 1) if t.side else None
    kw.update(title=title, home=home.center, home_the=the, gm=home.gm, gm_model=home.gm_model, radius=home.radius, orbit=n["on_orbit"], period=float(t.orbit.period),
              h=float(r["h_km"]), coast=float(t.coast_days), eps=float(n["eps_km"]), side=side)

    def script(ml):
        line = (lambda a, dv, d: f"'{a}', {_val(dv, True)}, {'NaN' if d is None else _num(d, True)}") if ml else (
            lambda a, dv, d: f'("{a}", {_val(dv, False)}, {None if d is None else _num(d, False)}),')
        part = "MANIFOLD" if t.side else "ON"
        c = "%" if ml else "#"
        return fill(TO.REACH_M if ml else TO.REACH_PY, ml, model=T.CR3BP_M if ml else T.CR3BP_PY, manifold=getattr(TO, f"REACH_{'M' if ml else 'PY'}_{part}"),
                    burns="\n    ".join(line(*q) for q in rows), gm_note=f"\n{c}   (there <<p2>> has the mass of the Earth and the Moon together)" if m.primaries[0] == "SUN" and the == "the Earth" else "",
                    plot_manifold="" if not t.side else "plot3(coast(:,1), coast(:,2), coast(:,3), 'LineWidth', 1.2)\n" if ml else "ax.plot(*coast.y[:3], lw=1.2)\n", **kw)
    expect = dict(departure_m_s=(t.dv_departure, 0.01), total_m_s=(t.total_ms, 0.01), flight_days=(t.days, 1e-4), inclination_deg=(t.inclination, 1e-3))
    expect.update({f"{names[b['name']]}_m_s": (1e3 * float(np.linalg.norm(b["dv"])), 0.01) for b in after})
    k = page._r["transfers"].index(t)
    halo = _call_library("orbit_transfer", "search", page._jobs["orbit_transfer_job"]["kw"], title, extra=f'''
for t in out["transfers"]:
    print(f"{{t.days:.2f}} days: departure {{t.dv_departure:.1f}} m/s, after it {{t.dv_after:.1f}} m/s, inclination {{t.inclination:.1f}} deg")
t = out["transfers"][{k}]                              # t.burns, t.arcs (states), t.times (days)
''')
    return Code(title, script(False), script(True), halo, expect)


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def manifold(page):
    """The manifold on the page: monodromy matrix, direction, arcs, section."""
    b = page._b
    if b is None:
        raise NothingToShow("There is no manifold for these inputs.")
    po, m, stable, near = b["orbit"], b["orbit"].model, b["stable"], b["realm"] == "secondary"
    kind, name = "stable" if stable else "unstable", page.orbit.currentText()
    title = f"{kind[:1].upper() + kind[1:]} manifold of an orbit: {name}, {_name(m.primaries[0])}–{_name(m.primaries[1])}"
    kw = _model_parts(m)
    k = b["at"]
    a_, b_ = (1, 4) if near else (0, 3)                          # what the section shows
    names = ("x", "y", "z", "vx", "vy", "vz")
    from ..manifold_steps import T_MAX
    t_max = T_MAX[b["realm"]] * (-1 if stable else 1)
    kw.update(title=title, kind=kind, x0=po.x0, period=float(po.period), eps_km=float(b["eps_km"]), side=np.round(_unit(b["seeds"][0, :3] - b["points"][0, :3]), 1),
              section_name="x = 1 - mu" if near else "y = 0, beyond the larger body", way="back in time" if stable else "forward", t_max=t_max, phase=float(b["phases"][k]), n=24,
              name_a=names[a_], name_b=names[b_], pick_note="the smallest: this deviation shrinks" if stable else "the largest: this deviation grows")
    hit = np.isfinite(b["crossing_days"][k])
    word = [names[q] for q in (a_, b_)]
    day = m.tstar / DAY
    rp = ('print(f"crossing_days = {abs(t) * T_s / 86400:.8f}")\n' + "\n".join(f'print(f"crossing_{w} = {{y[{q}]:.10f}}")' for w, q in zip(word, (a_, b_)))
          if hit else 'print("this point does not reach the section in the time given")')
    rm = ("fprintf('crossing_days = %.8f\\n', abs(t)*T_s/86400);\n" + "\n".join(f"fprintf('crossing_{w} = %.10f\\n', y({q + 1}));" for w, q in zip(word, (a_, b_)))
          if hit else "disp('this point does not reach the section in the time given')")
    py = fill(TO.MANIFOLD_PY, model=T.CR3BP_PY, pick="np.argmin(np.abs(values))" if stable else "np.argmax(np.abs(values))", idx=0 if near else 1, value="(1 - mu)" if near else "0",
              terminal="section.terminal = True                  # the first crossing is enough\n" if near else "", condition="" if near else " if y[0] < -mu", report=rp, a=a_, b=b_,
              color="tab:blue" if stable else "tab:red", **kw)
    ml = fill(TO.MANIFOLD_M, True, model=T.CR3BP_M, pick="min" if stable else "max", idx=1 if near else 2, value="(1 - mu)" if near else "0", stop=1 if near else 0,
              condition="find(te ~= 0, 1)" if near else "find(ye(:, 1) < -mu, 1)", report=rm, a=a_ + 1, b=b_ + 1, color="[0 0.45 0.74]" if stable else "[0.85 0.33 0.1]", **kw)
    grow = abs(b["multiplier"])
    expect = dict(eigenvalue=(b["value"], 1e-5 * abs(b["value"])), determinant=(1.0, 1e-3 if grow < 1e4 else 1.0), jacobi_change=(b["dC"], max(1e-3 * abs(b["dC"]), 2e-13)))
    if hit:
        expect.update(crossing_days=(b["crossing_days"][k], 1e-5 * day * 10))
        expect.update({f"crossing_{w}": (b["crossing"][k, q], 1e-5) for w, q in zip(word, (a_, b_))})
    system, _, size, _, realm, eps = page.inputs()
    halo = f'''# {title}, with the Halo library
from halo import manifold_links as ML, manifold_steps as MS
from halo.models import CR3BP

m = CR3BP.system({system!r})
orbit = ML.member(ML.family(m, *{ML_NAMES(name)!r}), {size / 100.0!r})
b = MS.build(orbit, stable={stable!r}, realm={realm!r}, eps_km={float(eps)!r})
print("eigenvalues:", b["eigenvalues"])
print("change of the Jacobi constant by the step:", b["dC"])
print("days to the section, for each point:", b["crossing_days"])
print(b["crossing"])                                     # states on the section {b["section"]}
# b["arcs"]: the paths (point, time, state); b["times_days"]: their times
'''
    return Code(title, py, ml, halo, expect)


def ML_NAMES(name):
    from ..manifold_links import split_name
    return tuple(split_name(name))


def station_keeping(tab):
    """The first burn of the first flight on the tab, and a short flight with random errors."""
    r = tab._r
    if r is None:
        raise NothingToShow("Press “Compute the cost” first; the code is for the orbit and the errors on this tab.")
    m, first, e = r["orbit"].model, r["first"], r["errors"]
    from ..station_keeping import _growth
    kw = _model_parts(m)
    title = f"Station-keeping of a periodic orbit, {kw['p1']}–{kw['p2']}"
    stepwise = _growth(r["orbit"]) ** r["look_ahead"] > 300.0      # as in station_keeping.simulate
    looks = np.arange(0.5, r["look_ahead"] + 0.1, 0.5) if stepwise else np.array([r["look_ahead"]])
    kw.update(title=title, x0=r["start"], period=float(r["orbit"].period), burns=r["burns_per_rev"], ahead=float(r["look_ahead"]), looks=looks,
              pos=float(e["position_km"]), vel=float(e["velocity_cms"]), pct=float(e["burn_percent"]), known=first["known"], mean=f"{r['mean']:.2f}", trials=r["trials"],
              years=f"{r['years']:.2f}", number=5,
              burn_note="One crossing after the other: far ahead on an unstable orbit Newton's method needs a good start." if stepwise
              else "From no burn at all, straight to the crossing `look_ahead` revolutions away.",
              looks_note="one after the other, far ahead Newton needs a good start" if stepwise else "a list, to try others")
    dv = first["dv"] * m.vstar * 1e5
    tol = max(2e-3 * np.linalg.norm(dv), 2e-4)
    expect = {**{f"burn_{n}_cm_s": (q, tol) for n, q in zip("xyz", dv)}, "burn_cm_s": (float(np.linalg.norm(dv)), tol)}
    po = r["orbit"]
    halo = f'''# {title}, with the Halo library
import numpy as np
from halo import station_keeping as SK
from halo.cr3bp import PeriodicOrbit
from halo.models import CR3BP

m = CR3BP(mu={float(m.mu)!r}, lstar={float(m.lstar)!r}, tstar={float(m.tstar)!r}, primaries={tuple(m.primaries)!r})
orbit = PeriodicOrbit(m, np.array({[float(q) for q in po.x0]!r}), {float(po.period)!r})
r = SK.simulate(orbit, look_ahead={float(r["look_ahead"])!r}, burns_per_rev={r["burns_per_rev"]}, trials={r["trials"]},
                position_km={float(e["position_km"])!r}, velocity_cms={float(e["velocity_cms"])!r}, burn_percent={float(e["burn_percent"])!r})      # standard deviations
print(f"{{r['mean']:.3f}} m/s per year on average, 95 % of the flights need less than {{r['p95']:.3f}}")
print(f"{{r['kept']}} of {{r['trials']}} flights stayed near the orbit")
for look_ahead, mean, error, kept in SK.compare(orbit, looks=(1.0, 2.0), trials=20):      # other plans
    print(look_ahead, mean, error, kept)
'''
    return Code(title, fill(TO.STATION_PY, model=T.CR3BP_PY, **kw), fill(TO.STATION_M, True, model=T.CR3BP_M, **kw), halo, expect)


def own_trajectory(page):
    """The state shown, taken to the frame of the page; the file read and compared with the library; the flight as a GMAT script."""
    from .. import own_trajectory as OWN
    from .. import spice, synodic
    from .own_page import EXAMPLE
    own = page.own
    if own is None:
        raise NothingToShow("Open a trajectory first.")
    view = OWN.VIEWS[page.view.currentData()]
    where = 'Path(halo.__file__).parent / "data" / "example_flight.oem"' if page.path == EXAMPLE else repr(str(page.path))
    if page._table is None:
        read = f"own = OWN.read({where})"
    else:
        args = dict(frame=page.frame.currentData(), time=page.times.currentData(), length=page.length.currentData(), epoch=page.epoch.date().toString("yyyy-MM-dd"), scale=page.scale.currentData())
        read = f"own = OWN.read_table({where},\n                     " + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")"
    title = f"{own.name}: comparison with Halo's models"
    halo = f'''# {title}
{"from pathlib import Path" + chr(10) + "import halo" + chr(10) if page.path == EXAMPLE else ""}from halo import own_trajectory as OWN

{read}
print(len(own), "states,", own.days[-1], "days")             # own.et: TDB seconds past J2000; own.x: km, km/s
r = OWN.intervals(own)                                   # from each state to the next, with every model
for key, m in r["models"].items():
    print(key, "leaves", m["unexplained"], "of the bending unexplained")
for b in r["burns"]:
    print("velocity change [m/s]:", b.dv, "after", (b.et - own.et[0]) / 86400, "days")
for f in OWN.compare(own, burns=r["burns"]):             # the whole flight from the first state
    print(f.name, "ends", f.km[-1], "km from the file")
x = own.view({view.key!r})                                     # the states in the frame "{view.name}"
OWN.write(own, "halo_trajectory.csv", {view.key!r})
'''
    if page.refined():
        halo += f'''
from halo import model_change                            # the nearest trajectory of another model
q = model_change.refine(own, {page.refined().key!r}, burns=r["burns"], follows=r["best"])
print(q.name, "found" if q.converged else "not found", "in", len(q.history) - 1, "steps; largest gap between two arcs", q.gap_km, "km")
print("distance from the file:", q.km.mean(), "km on average, at most", q.km.max(), "km")
OWN.write(q.trajectory(), "halo_refined.csv", {view.key!r})
'''
    d = page._data
    k = int(np.argmin(np.abs(own.et - d["own"].et[min(page.slider.value(), len(d["own"]) - 1)])))
    if view.key == own.frame.key:
        code = Code(title, halo=halo, note="This version reads the file with the Halo library. Choose another frame under Show to get the change of frame in plain Python and MATLAB as well.")
    else:
        code = _frame_change(synodic.conversion(own.x[k], own.et[k], own.frame, view), spice.et2utc(float(own.et[k]), "ISOC", 3) + " UTC", halo)
        code.title = f"{own.name}: a state in the frame {view.name}, and the comparison with Halo's models"
    if page._r is None or own.frame.axes != "J2000":
        return code
    r = page._r["intervals"]
    title, code.title = code.title, own.name
    code = with_gmat(code, center=own.frame.centre, x0=own.x[0], et0=own.et[0], days=own.days[-1],
                     bodies=[b for b in ("EARTH", "MOON", "SUN", "VENUS", "MARS_BARYCENTER", "JUPITER_BARYCENTER", "SATURN_BARYCENTER") if b != own.frame.centre],
                     burns=[((b.et - own.et[0]) / DAY, b.dv / 1e3) for b in r["burns"]], notes=(
                         "The first state of the file, with the velocity changes that Halo found in it.", *(
                             ["The file follows a model with the oblateness of the Earth, which is not in this script."] if r["best"] == "nbody+j2" else []), OTHER_EPHEMERIS))
    code.title = title
    return code


def _call_library(module, function, kw, title, extra=""):
    from .provenance import _py
    args = ",\n    ".join(f"{k}={_py(v)}" for k, v in kw.items() if k not in ("progress", "cancel"))
    return f"# {title}, with the Halo library\nfrom halo import {module}\n\nout = {module}.{function}(\n    {args},\n)\n{extra}"


def _job_halo(page):
    from .provenance import job_snippet
    if page.result.get("mode") == "star" and "star_search_job" in page._jobs:
        return job_snippet("star_search_job", page._jobs["star_search_job"]["kw"], page.title)
    name, rec = [(k, v) for k, v in page._jobs.items() if k in ("design_mga", "launch_window_scan", "dv_tof_tradeoff", "moon_transfer_job", "sample_return")
                 or "sample" in k][-1]
    return job_snippet(name, rec["kw"], page.title)


PAGES = {"SolarSystemAtlasPage": atlas, "MissionsPage": missions, "PapersPage": papers, "OrbitBasicsPage": orbit_basics, "TransferPage": interplanetary, "MoonToursPage": moon_tours, "CR3BPPage": periodic,
         "ConnectionsPage": connections, "CyclersPage": cyclers, "ModelFidelityPage": fidelity, "LaunchVehiclePage": rockets,
         "CorrectionPage": correction, "FramesPage": frames, "OrbitTransferPage": reach_orbit, "ManifoldStepsPage": manifold, "IntegratorsPage": integrators, "PoincarePage": poincare, "BurnSearchPage": burn_search, "OwnTrajectoryPage": own_trajectory}


def code_for(page) -> Code:
    from .page_code import whole_page
    f = PAGES.get(type(page).__name__)
    if f is None:
        raise NothingToShow("This page computes nothing, so it has no code.")
    everything = whole_page(page)
    try:
        code = f(page)
    except NothingToShow as e:
        if not everything:
            raise
        code = Code(page.title, note=str(e))                # the open tab has no result, the page has
    code.page = everything
    return code


# --------------------------------------------------------------------------- dialog
def show_code_export_dialog(win, page):
    from PySide6 import QtGui, QtWidgets

    from .script_console import Highlighter
    try:
        code = code_for(page)
    except NothingToShow as e:
        win.status.setText(str(e))
        QtWidgets.QMessageBox.information(win, "Code", str(e))
        return None
    dlg = QtWidgets.QDialog(win)
    dlg.setWindowTitle(f"Code: {code.title}")
    dlg.resize(900, 700)
    v = QtWidgets.QVBoxLayout(dlg)
    head = QtWidgets.QLabel("The same computation as a script. Change a number, run it again and see what happens."
                            if code.python else code.note)
    head.setWordWrap(True)
    v.addWidget(head)
    tabs = dlg.tabs = QtWidgets.QTabWidget()
    font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
    dlg._hl = []
    for label, text in (("Python", code.python), ("MATLAB", code.matlab), ("Python with Halo", code.halo), ("NASA GMAT", code.gmat), ("Python, whole page", code.page)):
        if text:
            ed = QtWidgets.QPlainTextEdit(text)
            ed.setFont(font)
            ed.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
            ed.setProperty("lang", label)
            dlg._hl.append(Highlighter(ed.document(), comment="%" if label in ("MATLAB", "NASA GMAT") else "#"))
            tabs.addTab(ed, label)
    v.addWidget(tabs, 1)
    lab, n = dlg.lab, dlg.hint = QtWidgets.QLabel(), QtWidgets.QLabel()
    n.setObjectName("hint")
    for q in (lab, n):
        q.setWordWrap(True)
        v.addWidget(q)
    values = ", ".join(f"{k} = {x:,.6g}".replace(",", "") for k, (x, _) in list(code.expect.items())[:6])
    row = QtWidgets.QHBoxLayout()
    b_copy, b_save, b_run = (QtWidgets.QPushButton(t) for t in ("Copy", "Save…", "Open in the Python console"))
    b_run.setToolTip("Runs inside the app. The plots need Matplotlib.")
    for b in (b_copy, b_save, b_run):
        row.addWidget(b)
    row.addStretch(1)
    close = QtWidgets.QPushButton("Close")
    close.clicked.connect(dlg.close)
    row.addWidget(close)
    v.addLayout(row)

    def lang():
        return tabs.currentWidget().property("lang")

    def copy():
        QtWidgets.QApplication.clipboard().setText(tabs.currentWidget().toPlainText())
        win.status.setText(f"{lang()} script copied")

    def save():
        ext, kind = {"MATLAB": (".m", "MATLAB (*.m)"), "NASA GMAT": (".script", "GMAT (*.script)")}.get(lang(), (".py", "Python (*.py)"))
        stem = re.sub(r"\W+", "_", code.title).strip("_").lower()[:60]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(dlg, "Save the script", f"{stem}{ext}", kind)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(tabs.currentWidget().toPlainText())

    def run():
        win.console_dock.editor.setPlainText(tabs.currentWidget().toPlainText())
        win.console_dock.show()
        win.console_dock.raise_()
        dlg.close()
    b_copy.clicked.connect(copy)
    b_save.clicked.connect(save)
    b_run.clicked.connect(run)

    def turned(*_):
        gmat = lang() == "NASA GMAT"
        b_run.setEnabled(lang().startswith("Python"))
        if gmat:
            lab.setText("<b>To compare:</b> the last line of the file GMAT writes, with Halo's own last state at the top of the script.")
            n.setText("GMAT is NASA's General Mission Analysis Tool, free from sourceforge.net/projects/gmat. Continue there with drag, finite burns, "
                      "eclipses or orbit determination.")
        else:
            lab.setText(f"<b>On the page now:</b> {values}. The script prints the same names." if values else "")
            n.setText(code.note if code.python else "")
        if lang() == "Python, whole page":
            lab.setText("Every computation on the page with the Halo library, in the order it was made: also what the other tabs show.")
            n.setText("")
        lab.setVisible(bool(lab.text()))
        n.setVisible(bool(n.text()))
    tabs.currentChanged.connect(turned)
    turned()
    dlg.show()
    return dlg
