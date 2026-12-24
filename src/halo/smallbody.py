"""Scenario A2: rendezvous (and sample return) with any asteroid or comet in
the JPL Small-Body Database.

Target ephemeris, two levels:
  search      osculating elements at the SBDB epoch, two-body about the Sun
  refinement  a Horizons SPK over the mission span, loaded into the SPICE pool
              (comets always use the SPK: non-gravitational terms)

JPL's own precomputed mission design results (SB Mission Design, NHATS) are
used for screening and cross-checks, never as the solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import constants as C
from . import jpl
from .mga import kep2cart, porkchop

JD_J2000 = 2451545.0


class CoverageError(ValueError):
    """A requested epoch lies outside the target ephemeris' coverage."""


@dataclass
class SmallBody:
    name: str
    spkid: str
    elements: dict            # a [AU], e, i, om, w, ma [deg], epoch [JD TDB]
    condition_code: str = ""
    data_arc: str = ""
    kind: str = "asteroid"
    phys: dict = field(default_factory=dict)
    use_spk: bool = False
    des: str = ""
    raw: dict = field(default_factory=dict, repr=False)
    spk_id: int | None = None
    kernel: str | None = None                 # SPK with this body's states (loaded on first use in any process)
    ephemeris: dict = field(default_factory=dict)   # provenance: source, solution, retrieved, coverage, sha256

    @classmethod
    def from_sbdb(cls, sstr: str) -> "SmallBody":
        d = jpl.sbdb(sstr)
        o = d["orbit"]
        el = {e["name"]: float(e["value"]) for e in o["elements"] if e.get("value") not in (None, "")}
        el["epoch"] = float(o["epoch"])
        if "a" not in el and "q" in el:
            el["a"] = el["q"] / (1 - el["e"])
        if "ma" not in el and "tp" in el:
            n = np.degrees(np.sqrt(C.GM["SUN"] / (el["a"] * C.AU) ** 3)) * C.DAY
            el["ma"] = n * (el["epoch"] - el["tp"])
        phys = {p["name"]: p.get("value") for p in d.get("phys_par", [])}
        kind = "comet" if d["object"].get("kind", "").startswith("c") else "asteroid"
        return cls(d["object"]["fullname"], str(d["object"]["spkid"]), el, str(o.get("condition_code", "")),
                   str(o.get("data_arc", "")), kind, phys, des=str(d["object"].get("des", "")), raw=d)

    # -------------------------------------------------- ephemeris
    def state(self, et) -> np.ndarray:
        """Heliocentric ECLIPJ2000 states (n, 6), km and km/s."""
        et = np.atleast_1d(np.asarray(et, float))
        if self.use_spk:
            from . import spice
            sid = int(self.spk_id or self.spkid)
            if self.kernel:
                spice.activate(self.kernel, sid)
            cov = self.ephemeris.get("coverage")
            if cov is not None and (et.min() < cov[0] - 1e-3 or et.max() > cov[1] + 1e-3):
                raise CoverageError(f"{self.name}: epochs {spice.et2utc(float(et.min()), 'ISOC', 0)} to "
                                    f"{spice.et2utc(float(et.max()), 'ISOC', 0)} outside the ephemeris coverage "
                                    f"{spice.et2utc(cov[0], 'ISOC', 0)} to {spice.et2utc(cov[1], 'ISOC', 0)} "
                                    f"({self.ephemeris.get('source', 'SPK')})")
            return np.atleast_2d(spice.state(str(sid), et, "SUN", "ECLIPJ2000"))
        e = self.elements
        a = e["a"] * C.AU
        n = np.sqrt(C.GM["SUN"] / a**3)
        t_el = (e["epoch"] - JD_J2000) * C.DAY
        M = np.radians(e["ma"]) + n * (et - t_el)
        d = np.radians
        r, v = kep2cart(a, e["e"], d(e["i"]), d(e["om"]), d(e["w"]), M, C.GM["SUN"])
        return np.hstack([np.atleast_2d(r), np.atleast_2d(v)])

    __call__ = state

    def source_info(self) -> dict:
        """Identity of the ephemeris used for this target (also the cache identity)."""
        import hashlib
        import json
        if self.use_spk:
            return dict(target=self.name, spkid=str(self.spkid), source=self.ephemeris.get("source", "SPK"),
                        solution=self.ephemeris.get("solution"), retrieved=self.ephemeris.get("retrieved"),
                        frame="ECLIPJ2000", time_scale="TDB", coverage=self.ephemeris.get("coverage"),
                        digest=self.ephemeris.get("sha256"), kernel=self.kernel)
        el = {k: self.elements[k] for k in sorted(self.elements)}
        dg = hashlib.sha256(json.dumps(el, sort_keys=True).encode()).hexdigest()
        orbit = self.raw.get("orbit", {}) if self.raw else {}
        return dict(target=self.name, spkid=str(self.spkid), source="SBDB osculating elements (two-body, screening)",
                    solution=dict(orbit_id=orbit.get("orbit_id"), soln_date=orbit.get("soln_date")),
                    epoch_jd=self.elements.get("epoch"), frame="ECLIPJ2000", time_scale="TDB", coverage=None,
                    digest=dg, kernel=None)

    def load_spk(self, start: str, stop: str, directory: Path | None = None) -> Path:
        """Fetch a Horizons SPK over [start, stop] and switch to it."""
        import spiceypy as sp
        from . import spice
        directory = Path(directory or jpl.CACHE_DIR / "spk")
        out = directory / f"{self.spkid}_{start[:10]}_{stop[:10]}.bsp"
        if not out.exists():
            try:
                self._fetch_spk(start, stop, out)
            except jpl.JPLError as e:
                if "SPK creation is not available" not in str(e):
                    raise
                # objects with precomputed ephemerides: build a local SPK from vectors
                self._spk_from_vectors(start, stop, out)
        spice.load(str(out))
        ids = list(sp.spkobj(str(out)))
        self.spk_id = int(ids[0]) if ids else None
        self.use_spk = True
        self.kernel = str(out)
        self.ephemeris = spk_provenance(out, self.spk_id, source="JPL Horizons (SPK or state vectors written to SPK)")
        spice.activate(out, self.spk_id)
        return out

    def _command(self):
        des = self.des or self.spkid
        if self.kind == "comet":
            return f"DES={des};CAP;NOFRAG;"
        return f"{des};" if des.isdigit() else f"DES={des};"

    def _spk_from_vectors(self, start, stop, out, step="1 d"):
        from . import export
        jd, X = jpl.horizons_vectors(self._command(), start, stop, step)
        et = (jd - JD_J2000) * C.DAY
        export.write_spk(out, int(self.spkid), 10, "ECLIPJ2000", et, X, degree=7,
                         comment=f"Horizons vectors for {self.name}, step {step}")

    def _fetch_spk(self, start, stop, out):
        # numbered asteroids: "<number>;" (small-body record); others by designation
        jpl.horizons_spk(self._command(), start, stop, out)

    def reosculate(self, et: float):
        """Replace the search-level elements by osculating elements at et,
        taken from the loaded SPK (SBDB epochs can be years old: two-body
        propagation of Bennu's 2011 elements is off by ~8e6 km in 2025)."""
        from .mga import cart2kep
        x = self.state(et)[0] if self.use_spk else None
        if x is None:
            raise RuntimeError("load an SPK first (load_spk)")
        a, e, i, om, w, nu = cart2kep(x[:3], x[3:], C.GM["SUN"])
        E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
        M = E - e * np.sin(E)
        self.elements = dict(a=a / C.AU, e=e, i=np.degrees(i), om=np.degrees(om), w=np.degrees(w),
                             ma=np.degrees(M) % 360, epoch=et / C.DAY + JD_J2000)
        return self.elements

    # -------------------------------------------------- card
    def card(self, et_mission: float | None = None) -> dict:
        cc = self.condition_code
        notes = []
        if et_mission is not None and not self.use_spk:
            age = abs(et_mission / C.DAY + JD_J2000 - self.elements["epoch"]) / 365.25
            if age > 1:
                notes.append(f"element epoch is {age:.1f} years from the mission epoch: two-body "
                             "propagation is a screening approximation only; load the SPK")
        try:
            if int(cc) >= 5:
                notes.append(f"condition code {cc}: poorly determined orbit; a rendezvous is a navigation "
                             "problem as much as a trajectory problem")
        except ValueError:
            pass
        if self.kind == "comet":
            notes.append("comet: use the Horizons SPK (non-gravitational model) for refinement")
        e = self.elements
        return dict(name=self.name, spkid=self.spkid, kind=self.kind, a_AU=e.get("a"), e=e.get("e"),
                    i_deg=e.get("i"), q_AU=e.get("a", 0) * (1 - e.get("e", 0)), epoch_JD=e.get("epoch"),
                    condition_code=cc, data_arc_days=self.data_arc,
                    H=self.phys.get("H"), diameter_km=self.phys.get("diameter"), GM=self.phys.get("GM"),
                    rot_per_h=self.phys.get("rot_per"), spec=self.phys.get("spec_B") or self.phys.get("spec_T"),
                    notes=notes)


# ------------------------------------------------------------ catalogue
QUERY_FIELDS = ["full_name", "spkid", "pdes", "kind", "class", "neo", "pha", "a", "e", "i", "om", "w", "ma",
                "epoch", "q", "ad", "H", "diameter", "condition_code", "data_arc"]


def spk_provenance(path, body: int, source: str) -> dict:
    """Coverage, digest and retrieval date of an SPK for one body."""
    import datetime as _dt
    import hashlib
    import spiceypy as sp
    path = Path(path)
    cov = sp.wnfetd(sp.spkcov(str(path), int(body)), 0)
    return dict(source=source, kernel=path.name, frame="ECLIPJ2000", center="SUN", time_scale="TDB",
                coverage=[float(cov[0]), float(cov[1])],
                retrieved=_dt.datetime.fromtimestamp(path.stat().st_mtime, _dt.timezone.utc).strftime("%Y-%m-%d"),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def query(constraints: dict | None = None, limit: int = 2000, fields=QUERY_FIELDS) -> list[dict]:
    """SBDB Query as a list of dicts, e.g.
    query({"AND": ["a|LT|1.5", "e|LT|0.25", "i|LT|8"]}, sb_kind="a", sb_group="neo")."""
    d = jpl.sbdb_query(fields, sb_cdata=constraints, limit=limit)
    rows = jpl.table(d)
    for r in rows:
        for k in ("a", "e", "i", "om", "w", "ma", "epoch", "q", "ad", "H", "diameter"):
            if r.get(k) not in (None, ""):
                r[k] = float(r[k])
    return rows


def hohmann_proxy(a, e, i, r1=1.0):
    """Analytic rendezvous proxy [km/s]: Hohmann transfer between circular
    orbits of radius r1 [AU] and a [AU] (the target orbit circularised), with
    the plane change combined at the far apsis. Returns (dv_dep, dv_arr)."""
    a = np.asarray(a, float)
    i = np.radians(np.asarray(i, float))
    mu = C.GM["SUN"]
    R1, R2 = r1 * C.AU, a * C.AU
    at = 0.5 * (R1 + R2)
    v1 = np.sqrt(mu / R1)
    vp = np.sqrt(mu * (2 / R1 - 1 / at))
    va = np.sqrt(mu * (2 / R2 - 1 / at))
    v2 = np.sqrt(mu / R2)
    dv1 = np.abs(vp - v1)
    dv2 = np.sqrt(va**2 + v2**2 - 2 * va * v2 * np.cos(i))
    del e
    return dv1, dv2


def rank(rows, key="proxy"):
    a = np.array([r["a"] for r in rows])
    e = np.array([r["e"] for r in rows])
    i = np.array([r["i"] for r in rows])
    d1, d2 = hohmann_proxy(a, e, i)
    for r, x, y in zip(rows, d1, d2):
        r["proxy_dv_dep"], r["proxy_dv_arr"], r["proxy"] = float(x), float(y), float(x + y)
    return sorted(rows, key=lambda r: r[key])


# ------------------------------------------------------------ transfers
def departure_dv(vinf, r_park=C.RADIUS["EARTH"] + 200.0, mu=C.GM["EARTH"]):
    """Impulse from a circular parking orbit for a given v_inf (km/s)."""
    return np.sqrt(np.asarray(vinf) ** 2 + 2 * mu / r_park) - np.sqrt(mu / r_park)


def entry_speed(vinf, r_entry=C.RADIUS["EARTH"] + 125.0, mu=C.GM["EARTH"]):
    return np.sqrt(np.asarray(vinf) ** 2 + 2 * mu / r_entry)


def rendezvous_porkchop(target: SmallBody, dep_mjd, tof_days, maxrev=2, r_park=None):
    """Direct two-impulse rendezvous grid (multi-rev on by default). Reports
    both conventions: launch C3 + spacecraft Delta-v (dv_arr), and total
    Delta-v from a parking orbit (dv_total, when r_park is given)."""
    pc = porkchop("EARTH", target.state, dep_mjd, tof_days, maxrev=maxrev, r_park=r_park)
    pc["dv_arr"] = pc["vinf_arr"]
    return pc


def mode_m(sstr: str, mjd0: int, span: int, tof_min: int, tof_max: int, step: int):
    """SB Mission Design Mode M porkchop (ballistic): grids of v_inf at
    departure and arrival over departure date x time of flight."""
    d = jpl.mdesign(sstr=sstr, mjd0=mjd0, span=span, **{"tof-min": tof_min, "tof-max": tof_max, "step": step})
    dep = np.array(d["dep_date"], float)
    tof = np.array(d["tof"], float)
    vd = np.array(d["vinf_dep"], float)
    va = np.array(d["vinf_arr"], float)
    if vd.shape == (len(tof), len(dep)):
        vd, va = vd.T, va.T
    return dict(dep_mjd=dep, tof_days=tof, vinf_dep=vd, vinf_arr=va, object=d.get("object", {}),
                warning=d.get("warning"), version=d["signature"]["version"])


def mjd_to_mjd2000(mjd):
    return np.asarray(mjd, float) - 51544.0


def compare_with_mode_m(target: SmallBody, jplgrid: dict, maxrev=0):
    """Recompute JPL's Mode M grid with our Lambert solver and the target's
    search-level ephemeris; report the minimum-v_inf cells of both."""
    dep2000 = mjd_to_mjd2000(jplgrid["dep_mjd"])
    pc = porkchop("EARTH", target.state, dep2000, jplgrid["tof_days"], maxrev=maxrev)
    J = jplgrid["vinf_dep"] + jplgrid["vinf_arr"]
    M = pc["vinf_dep"] + pc["vinf_arr"]
    with np.errstate(invalid="ignore"):
        ij = np.unravel_index(np.nanargmin(np.where(J > 0, J, np.nan)), J.shape)
        im = np.unravel_index(np.nanargmin(M), M.shape)
        diff = np.where(J > 0, M - J, np.nan)
    return dict(jpl_min=float(J[ij]), jpl_cell=(float(jplgrid["dep_mjd"][ij[0]]), float(jplgrid["tof_days"][ij[1]])),
                ours_min=float(M[im]), ours_cell=(float(jplgrid["dep_mjd"][im[0]]), float(jplgrid["tof_days"][im[1]])),
                median_abs_diff=float(np.nanmedian(np.abs(diff))), ours=pc, diff=diff)


# ------------------------------------------------------------ pipeline
def mode_a(year: int, lim: int = 500, crit: int = 3) -> dict:
    """SB Mission Design Mode A (crit 3: sorted by total Delta-v) as
    {designation: row dict}."""
    d = jpl.mdesign(lim=lim, crit=crit, year=str(year))
    return {r["pdes"]: r for r in jpl.table(d)}


def proxy_vs_mode_a(rows, year, lim=500):
    """Spearman rank correlation between the analytic proxy and Mode A total
    Delta-v on the objects present in both lists."""
    from scipy.stats import spearmanr
    ma = mode_a(year, lim)
    common = [r for r in rows if r.get("pdes") in ma]
    if len(common) < 5:
        return dict(n=len(common), rho=np.nan)
    a = [r["proxy"] for r in common]
    b = [float(ma[r["pdes"]]["dv_tot"]) for r in common]
    rho, p = spearmanr(a, b)
    return dict(n=len(common), rho=float(rho), p=float(p), pairs=list(zip([r["pdes"] for r in common], a, b)))


def screen(constraints, year: int, *, limit=300, n_porkchop=15, n_opt=5, maxrev=1, check_mode_a=True,
           dep_step=10.0, tof=(90.0, 720.0, 15.0)):
    """Filter -> rank by proxy -> (Mode A check) -> porkchop the survivors over
    launch year `year` -> keep the best cells; search-level ephemerides
    (two-body from SBDB elements; check the element epochs in the cards)."""
    from .spice import et_to_mjd2000, utc2et
    rows = rank(query(constraints, limit=limit))
    report = dict(n_queried=len(rows))
    if check_mode_a:
        try:
            report["mode_a"] = proxy_vs_mode_a(rows, year)
        except jpl.JPLError as e:
            report["mode_a"] = dict(error=str(e))
    t0 = float(et_to_mjd2000(utc2et(f"{year}-01-01")))
    dep = np.arange(t0, t0 + 365.0, dep_step)
    tofs = np.arange(*tof)
    out = []
    for r in rows[:n_porkchop]:
        el = dict(a=r["a"], e=r["e"], i=r["i"], om=r["om"], w=r["w"], ma=r["ma"], epoch=r["epoch"])
        t = SmallBody(r["full_name"].strip(), str(r["spkid"]), el, str(r.get("condition_code", "")), str(r.get("data_arc", "")))
        pc = porkchop("EARTH", t.state, dep, tofs, maxrev=maxrev)
        J = pc["vinf_dep"] + pc["vinf_arr"]
        i, j = np.unravel_index(np.nanargmin(J), J.shape)
        out.append(dict(name=t.name, pdes=r.get("pdes"), proxy=r["proxy"], best=float(J[i, j]),
                        dep_mjd2000=float(dep[i]), tof=float(tofs[j]), vinf_dep=float(pc["vinf_dep"][i, j]),
                        vinf_arr=float(pc["vinf_arr"][i, j]), condition_code=r.get("condition_code"),
                        element_age_years=float(abs((r["epoch"] - JD_J2000) / 365.25 - (t0 + 182) / 365.25))))
    out.sort(key=lambda o: o["best"])
    if check_mode_a and "rho" in report.get("mode_a", {}):
        from scipy.stats import spearmanr
        ma = {p_: float(b) for p_, _, b in report["mode_a"]["pairs"]}
        both = [o for o in out if o["pdes"] in ma]
        if len(both) >= 5:
            rho, _ = spearmanr([o["best"] for o in both], [ma[o["pdes"]] for o in both])
            report["porkchop_vs_mode_a"] = dict(n=len(both), rho=float(rho))
    report["candidates"] = out[:max(n_opt, 1)]
    report["all"] = out
    return report


# ------------------------------------------------------- target uncertainty
def sbdb_covariance(sstr: str) -> dict:
    """Orbit covariance from SBDB (cov=mat): nominal (e, q [AU], tp [JD TDB],
    node, peri, i [deg]) and the 6x6 matrix, at the covariance epoch."""
    d = jpl.get("sbdb", {"sstr": sstr, "cov": "mat", "full-prec": 1})
    c = d["orbit"].get("covariance")
    if not c:
        raise jpl.JPLError(f"no covariance for {sstr}")
    if "elements" in c:
        nominal = np.array([float(e["value"]) for e in c["elements"]])
    else:
        # nominal from the orbit solution (covariances with non-gravitational
        # parameters carry no element list); only the 6 x 6 orbital block is used
        el = {e["name"]: float(e["value"]) for e in d["orbit"]["elements"]}
        nominal = np.array([el["e"], el["q"], el["tp"], el["om"], el["w"], el["i"]])
    P = np.array([[float(v) for v in row] for row in c["data"]])[:6, :6]
    return dict(labels=c["labels"][:6], nominal=nominal, P=P, epoch=float(c["epoch"]),
                condition_code=str(d["orbit"].get("condition_code", "")))


def _cov_elements_to_state(E, et):
    """(e, q, tp, node, peri, i) rows -> heliocentric ECLIPJ2000 states at et."""
    e, q, tp, om, w, inc = E.T
    a = q / (1 - e) * C.AU
    n = np.sqrt(C.GM["SUN"] / a**3)
    M = n * (et - (tp - JD_J2000) * C.DAY)
    d = np.radians
    r, v = kep2cart(a, e, d(inc), d(om), d(w), M, C.GM["SUN"])
    return np.hstack([np.atleast_2d(r), np.atleast_2d(v)])


def position_uncertainty(cov: dict, et, n_samples: int = 2000, seed: int = 0) -> dict:
    """Monte Carlo map of the SBDB element covariance to the target state at
    epoch(s) et (two-body; perturbations ignored over the mapping interval).
    Returns per epoch the 1-sigma position covariance [km^2], its largest
    1-sigma axis [km] and the 1-sigma velocity magnitude spread [km/s]."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(cov["P"] + 1e-30 * np.eye(6))
    E = cov["nominal"] + rng.standard_normal((n_samples, 6)) @ L.T
    out = []
    for t in np.atleast_1d(et):
        X = _cov_elements_to_state(E, float(t))
        Pr = np.cov(X[:, :3].T)
        Pv = np.cov(X[:, 3:].T)
        out.append(dict(et=float(t), P_pos=Pr, sigma_max_km=float(np.sqrt(np.linalg.eigvalsh(Pr)[-1])),
                        sigma_v_km_s=float(np.sqrt(np.trace(Pv)))))
    return out[0] if np.ndim(et) == 0 else out
