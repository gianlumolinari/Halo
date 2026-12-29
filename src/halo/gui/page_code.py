"""Everything a page computed, as one Python script with the Halo library: the tab "Whole page" of the Code window.

The jobs come from the record each page keeps of them (name, inputs), in the order in which they ran. What a tab computes at
once, without a job, is added by the functions in TABS.
"""
from __future__ import annotations

import dataclasses

import numpy as np

HEAD = "import numpy as np\nfrom halo import workflows as W\n"
LIMIT = 6000                                           # characters of one argument; a longer one comes from an earlier result


class _Source:
    """Python text for the inputs of the jobs; keeps the imports and the objects used more than once."""

    def __init__(self):
        self.imports, self.lines, self.names, self.results = {}, [], {}, []

    def use(self, module, name):
        self.imports.setdefault(module, set()).add(name)

    def named(self, stem, text, key):
        if key not in self.names:
            taken = set(self.names.values())
            self.names[key] = next(n for k in range(1, 99) if (n := stem if k == 1 else f"{stem}_{k}") not in taken)
            self.lines.append(f"{self.names[key]} = {text}")
        return self.names[key]

    def __call__(self, v):
        from ..cr3bp import PeriodicOrbit
        from ..models import CR3BP
        from ..workflows import BodySet, cr3bp_model
        for out, res in self.results:                                      # a part of an earlier result
            path = _find(res, v)
            if path is not None:
                return out + path
        if isinstance(v, CR3BP):
            system = "-".join(p.lower().replace("_barycenter", "") for p in v.primaries)
            try:
                same = cr3bp_model(system).mu == v.mu
            except Exception:  # noqa: BLE001 - not one of the systems by name
                same = False
            if same:
                return self.named("m", f"W.cr3bp_model({system!r})", ("model", v.mu, v.lstar))
            self.use("halo.models", "CR3BP")
            return self.named("m", f"CR3BP(mu={float(v.mu)!r}, lstar={float(v.lstar)!r}, tstar={float(v.tstar)!r}, "
                                   f"primaries={tuple(v.primaries)!r})", ("model", v.mu, v.lstar))
        if isinstance(v, PeriodicOrbit):
            self.use("halo.cr3bp", "PeriodicOrbit")
            x = np.asarray(v.x0, float)
            extra = f", symmetry={v.symmetry!r}" if getattr(v, "symmetry", None) else ""
            return self.named("orbit", f"PeriodicOrbit({self(v.model)}, {self(x)}, {float(v.period)!r}{extra})", ("orbit", x.tobytes(), float(v.period)))
        if isinstance(v, BodySet):
            text = "W.BodySet()"
            name = self.named("bodies", text, ("bodies", tuple(v.small)))
            for b in v.small.values():
                line = f"{name}.add(W.resolve_target({(b.des or b.spkid)!r}))      # {b.name}"
                if line not in self.lines:
                    self.lines.append(line)
            return name
        if isinstance(v, np.ndarray):
            return f"np.array({v.tolist()!r})" if v.dtype != object else self(v.tolist())
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k!r}: {self(x)}" for k, x in v.items()) + "}"
        if isinstance(v, (list, tuple)):
            body = ", ".join(self(x) for x in v)
            return f"[{body}]" if isinstance(v, list) else f"({body}{',' if len(v) == 1 else ''})"
        if isinstance(v, (np.floating, np.integer, np.bool_)):
            return repr(v.item())
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            self.use(type(v).__module__, type(v).__name__)
            return f"{type(v).__name__}(" + ", ".join(f"{f.name}={self(getattr(v, f.name))}" for f in dataclasses.fields(v)
                                                      if f.init and not f.name.startswith("_")) + ")"
        return repr(v)


def _find(res, v, depth=3):
    """Where the object v is inside a result, as the text that takes it out; None when it is not there."""
    if v is res and isinstance(v, (dict, list)) and len(v) > 3:
        return ""
    if depth == 0 or not isinstance(v, (dict, list, np.ndarray)) or not isinstance(res, (dict, list, tuple)):
        return None
    if isinstance(v, np.ndarray) and v.size < 40 or not len(v):
        return None
    for k, q in res.items() if isinstance(res, dict) else enumerate(res):
        if q is v or (isinstance(q, dict) and isinstance(v, dict) and depth > 1 and _same(q, v)):
            return f"[{k!r}]"
        if isinstance(q, (dict, list, tuple)):
            path = _find(q, v, depth - 1)
            if path is not None:
                return f"[{k!r}]{path}"
    return None


def _same(a, b):
    return "launch_mjd" in a and a.get("launch_mjd") == b.get("launch_mjd") and a.get("dv_total") == b.get("dv_total")


def _contents(res):
    """One comment line on what a result holds."""
    if isinstance(res, dict):
        return "# keys: " + ", ".join(str(k) for k in list(res)[:14])
    if isinstance(res, (list, tuple)):
        return f"# a list of {len(res)}" + (f", each a {type(res[0]).__name__}" if len(res) else "")
    names = [n for n in vars(res) if not n.startswith("_")] if hasattr(res, "__dict__") else []
    return f"# a {type(res).__name__}" + (": " + ", ".join(names[:12]) if names else "")


def whole_page(page):
    """The script, or "" when the page has computed nothing yet."""
    from . import results
    src, blocks, left = _Source(), [], []
    kept = getattr(page, "_jobs", {})                     # with the key of the stored result
    jobs = {**{n: r for n, r in kept.items() if n not in getattr(page, "_tab_jobs", {}) and r.get("key")}, **getattr(page, "_tab_jobs", {})}
    jobs = {n: kept[n] if n in kept and kept[n].get("key") else r for n, r in jobs.items()}
    for name, rec in sorted(jobs.items(), key=lambda q: q[1].get("seq", 0)):
        res = results.load(rec["key"]) if rec.get("key") and results.exists(rec["key"]) else None
        args, much = [], False
        for k, v in rec["kw"].items():
            if k in ("progress", "cancel"):
                continue
            text = src(v)
            much |= len(text) > LIMIT
            args.append(f"    {k}={text},")
        if much:
            left.append(name)
            continue
        out = f"out_{name.removesuffix('_job')}"
        new, src.lines = src.lines, []
        blocks.append("\n".join([*new, f"{out} = W.{name}(", *args, ")", _contents(res) if res is not None else ""]).rstrip())
        if res is not None:
            src.results.append((out, res))
    for title, text in TABS.get(type(page).__name__, lambda p, s: [])(page, src):
        new, src.lines = src.lines, []
        blocks.append("\n".join([f"# {title}", *new, text.strip()]))
    if not blocks:
        return ""
    imports = "".join(f"from {m} import {', '.join(sorted(n))}\n" for m, n in sorted(src.imports.items()))
    end = f"\n\n# not included, because their inputs are too long to write out: {', '.join(left)}" if left else ""
    return f"# {page.title}: every computation on the page, in the order it was made, with the Halo library\n{HEAD}{imports}\n" + "\n\n".join(blocks) + end + "\n"


# ------------------------------------------------------------- what the tabs compute without a job
def _orbit_basics(p, s):
    s.imports.setdefault("halo", set()).add("orbit as O")

    def elements(el):
        return f"O.Elements({el.a!r}, {el.e!r}, {el.i!r}, {el.raan!r}, {el.argp!r}, {el.nu!r})"
    body = p.central()
    el = p.elements(body)
    out = [("The orbit, its ground track over a day, the drift by J2 and the eclipses of a year", f"""body = O.Body.get({body.name!r})
et0 = {p.epoch()!r}                                 # seconds past J2000, TDB
el = {elements(el)}      # a [km], e, then i, node, argument of periapsis, true anomaly [rad]
print(O.derived(el, body))
print(O.drift_summary(el, body))
track = O.ground_track(el, body, et0, np.linspace(0, 86400, 1500))
season = O.eclipse_season(el, body, et0, 365.25, step_days=0.5, n_orbit=1440)""")]
    pins = [q for q in p.pins if q["body"] == body.name] if p.pins else []
    if not pins:
        return out
    e1 = pins[min(max(p.man_from.currentIndex(), 0), len(pins) - 1)]["el"]
    rb = p.rb_factor.value() * max(e1.a, el.a)
    return [*out, ("The manoeuvres to the second orbit", f"""for name, value in O.transfer_summary({elements(e1)}, el, body, rb={rb!r}).items():
    print(name, value)""")]


def _periodic(p, s):
    po = p._po
    if po is None:
        return []
    s.imports.setdefault("halo", set()).add("cr3bp")
    return [("The orbit on the page: numbers, multipliers, forbidden region", f"""orbit = {s(po)}
print("Jacobi constant", orbit.jacobi, " period [d]", orbit.period * orbit.model.tstar / 86400, " stability index", orbit.stability)
print("Floquet multipliers", orbit.eig()[0])
surface = cr3bp.zero_velocity_surface(orbit.model, orbit.jacobi)      # its "vertices" and "faces" as arrays""")]


def _correction(p, s):
    if getattr(p, "_dc", None) is None:
        return []
    s.imports.setdefault("halo", set()).add("cr3bp_advanced as CA")
    a, b = p.system.currentData(), p.family.currentData()
    return [("Newton's method on the page, and the continuation of its family", f"""trace = CA.differential_correction_trace({a!r}, {b!r}, guess={s(p.guess())})
family = CA.pseudo_arclength_continuation_demo({a!r}, {b!r}, n_steps={p.steps.value()}, ds={p.ds.value()!r})""")]


def _rockets(p, s):
    s.imports.setdefault("halo", set()).update({"launch_vehicles as lv", "launch_window as lw"})
    status = {"Operational"} | ({"Retired", "Sold out"} if p.chk_retired.isChecked() else set()) | (
        {"In development"} if p.chk_dev.isChecked() else set())
    return [("The rockets that can launch the mission", f"""for r in lv.rank_vehicles({p.c3_sp.value()!r}, {float(p.wet_mass())!r}, sc_diam_m={p.sc_diam.value()!r}, sc_height_m={p.sc_h.value()!r},
                          status={sorted(status)!r}):
    print(r["spec"].name, r["capacity_kg"], "kg")"""),
            ("The launch times of five days, and the climb", f"""site = lw.LAUNCH_SITES[{p.lw_site.currentText()!r}]
times = lw.compute_launch_windows(site.lat_deg, site.lon_deg, {p.lw_inc.value()!r}, {p.lw_raan.value()!r}, start_utc={p.lw_date.date().toString("yyyy-MM-dd") + "T00:00:00"!r},
                                  n_days=5, target_hp_km={p.lw_hp.value()!r}, target_ha_km={p.lw_ha.value()!r}, az_range_deg=site.az_range_deg)
for t in times:
    print(t["utc"], t["node"], t["az_rot_deg"])
climb = lw.illustrate_ascent({p.lw_vehicle.currentText()!r}, site.lat_deg, site.lon_deg, site.alt_km, times[0]["utc"].replace(" UTC", ""),
                             {p.lw_hp.value()!r}, {p.lw_ha.value()!r}, {p.lw_inc.value()!r}, {p.lw_raan.value()!r}, node=times[0]["node"])""")]


TABS = {"OrbitBasicsPage": _orbit_basics, "CR3BPPage": _periodic, "CorrectionPage": _correction, "LaunchVehiclePage": _rockets}
