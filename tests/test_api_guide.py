"""The guide in docs/api: the examples run, names, links and numbers of equations exist, and equations of the guide, written out here
once more, agree with the library."""
import importlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from halo import constants as C
from halo import cislunar, cr3bp, departure, elements, model_change, orbit, orbit_transfer, proximity, refine, spice, synodic
from halo.models import CR3BP
from halo.propagate import kepler, lambert, propagate

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "docs" / "api"
CHAPTERS = sorted(API.glob("[01]*.md"))
PAGES = [API / "README.md", *CHAPTERS]
RAW = {f.name: f.read_text(encoding="utf-8") for f in [*PAGES, API / "reference.md"]}
TEXT = {name: re.sub(r"\$`([^`]+)`\$", r"$\1$", text) for name, text in RAW.items()}             # $`x`$ is the form of $x$ for italic text
BLOCKS = [(f"{f.name[:2]}-{k}", b) for f in CHAPTERS for k, b in enumerate(re.findall(r"```python\n(.*?)```", TEXT[f.name], re.S))]
BATTIN = {"8.59", "8.61", "8.71", "8.72", "8.73"}                    # numbers of equations in his book, cited in chapter 1
MATH = re.compile(r"```math\n(.*?)```", re.S)


def slug(title):
    """The anchor GitHub gives to a heading."""
    title = re.sub(r"[^\w\- ]", "", title.replace("`", "").strip().lower())
    return title.replace(" ", "-")


# ------------------------------------------------------------------ the text
@pytest.mark.parametrize("name,code", BLOCKS, ids=[n for n, _ in BLOCKS])
def test_example_runs(name, code, tmp_path):
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=240, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout.strip(), "prints nothing"


@pytest.mark.parametrize("name", TEXT)
def test_links_and_anchors_exist(name):
    anchors = {n: {slug(h) for h in re.findall(r"^#+ (.+)$", t, re.M)} for n, t in TEXT.items()}
    for target in re.findall(r"\]\((?!https?:|mailto:)([^)]+)\)", TEXT[name]):
        file, _, anchor = target.partition("#")
        assert not file or (API / file).exists(), target
        if anchor and (file or name) in anchors:
            assert anchor in anchors[file or name], target


def test_equations_are_numbered_without_gaps_and_references_exist():
    tags = {}
    for f in CHAPTERS:
        n = int(f.name[:2])
        found = [t for m in MATH.findall(TEXT[f.name]) for t in re.findall(r"^\\qquad\\text\{\((\d+\.\d+)\)\}$", m, flags=re.M)]
        assert found == [f"{n}.{k}" for k in range(1, len(found) + 1)], f.name
        tags |= dict.fromkeys(found, f.name)
    theorems = set()
    for f in CHAPTERS:
        found = re.findall(r"\*\*(?:Theorem|Lemma) (\d+\.\d+)[^*]*\*\*", TEXT[f.name])
        assert found == [f"{int(f.name[:2])}.{k}" for k in range(1, len(found) + 1)], f.name
        theorems |= set(found)
    for f in PAGES:
        text = re.sub(r"```.*?```", "", TEXT[f.name], flags=re.S)
        text = text.split("## Sources")[0] if f.name != "README.md" else text
        for t in re.findall(r"(?:Theorem|Theorems|Lemma) (\d+\.\d+)", text):
            assert t in theorems, f"{f.name}: Theorem {t}"
        for t in re.findall(r"(?<![\w.])\((\d+\.\d+)\)", re.sub(r"`[^`]*`", "", text)):
            assert t in tags or (f.name[:2] == "01" and t in BATTIN), f"{f.name}: ({t})"


@pytest.mark.parametrize("name", [f.name for f in CHAPTERS])
def test_every_theorem_has_a_proof_or_a_source(name):
    parts = re.split(r"\*\*(?:Theorem|Lemma) \d+\.\d+", TEXT[name])[1:]
    for p in parts:
        assert re.search(r"\*(Proof|Derivation|Sketch)", p) or re.search(r"proof (is|of)|proved in|see ", p), name + p[:120]


def _cited(text):
    """The numbers n of the marks [n] in the running text, also [1, 3] and [2–4]; a link [text](target) is not a mark."""
    text, out = re.sub(r"```.*?```", "", text, flags=re.S), set()
    for mark in re.findall(r"\[(\d[\d, –-]*)\](?!\()", text):
        for part in mark.split(","):
            a, _, b = part.strip().replace("–", "-").partition("-")
            out |= set(range(int(a), int(b or a) + 1))
    return out


def _sources(name):
    """Body of a chapter, its list of sources, and those of them that could not be opened (†)."""
    body, _, end = TEXT[name].partition("\n## Sources")
    works = {int(n): w for n, w in re.findall(r"^(\d+)\. (.*)$", end, re.M)}
    return body, works, {n for n, w in works.items() if "†" in w}


@pytest.mark.parametrize("name", [f.name for f in CHAPTERS])
def test_sources_are_listed_and_cited(name):
    body, works, _ = _sources(name)
    assert works, "no list of sources"
    assert _cited(body) == set(works)


@pytest.mark.parametrize("name", [f.name for f in CHAPTERS])
def test_every_theorem_and_equation_has_a_source(name):
    """A theorem is cited. An equation is cited close to it, or the text names the numbered equation from which it follows."""
    body, _, closed = _sources(name)
    for part in re.split(r"(?=\*\*(?:Theorem|Lemma) \d)|^(?=#{2,3} )", body, flags=re.M):
        if re.match(r"\*\*(?:Theorem|Lemma) \d", part):
            assert _cited(part) - closed, part[:80]
    missing = []
    for section in re.split(r"^(?=#{2,3} )", body, flags=re.M):
        blocks = re.split(r"\n\s*\n", re.sub(r"```.*?```", lambda m: re.sub(r"\n\s*\n", "\n", m[0]), section, flags=re.S))
        for k, block in enumerate(blocks):
            near = " ".join(blocks[max(0, k - 2):k + 3])
            for tag in re.findall(r"\\text\{\((\d+\.\d+)\)\}", block):
                named = set(re.findall(r"\((\d+\.\d+)\)", re.sub(r"```.*?```", "", near, flags=re.S))) - {tag}
                if not (_cited(near) - closed or named):
                    missing.append(tag)
    assert not missing


@pytest.mark.parametrize("name", [f.name for f in PAGES])
def test_math_is_shown_by_github(name):
    text = TEXT[name]
    assert text.count("```") % 2 == 0
    for m in MATH.findall(text):
        assert m.count("{") == m.count("}") and m.count(r"\left") - m.count(r"\leftarrow") == m.count(r"\right") - m.count(r"\rightarrow") - m.count(r"\rightharpoonup"), m
        assert r"\operatorname" not in m and r"\mbox" not in m
        assert r"\mathcal" not in m, m             # Chrome draws these letters as ordinary ones; the letters of Unicode are right
        assert r"\tag" not in m, m                  # GitHub turns it into an element of MathML that Chrome does not know: every symbol on its own line
        assert m.count(r"\begin") == m.count(r"\end")
    prose = re.sub(r"`[^`]*`", "", re.sub(r"```.*?```", "", text, flags=re.S))
    for line in prose.splitlines():
        assert line.count("$") % 2 == 0, line
        for m in re.findall(r"\$([^$]+)\$", line):
            assert m == m.strip() and m.count("{") == m.count("}"), m
            assert not re.search(r"\\[!-/:-@\[-`{-~]", m), m                                  # Markdown takes the backslash away: \, becomes a comma
            assert "|" not in m or not line.startswith("|"), line                          # a bar ends the cell of a table
    assert "`$*" not in RAW[name]                                                           # GitHub shows $`x`$* as text; $`x`$.* is a formula
    for line in re.sub(r"```.*?```", "", RAW[name], flags=re.S).splitlines():
        words = re.sub(r"\$[^$`]+\$", "FORMULA", re.sub(r"\$`[^`]+`\$|(?<!\$)`[^`]*`", "", line))
        for m in re.findall(r"(?<!\*)\*(?![*\s])(?:(?!\*).)+?(?<![\s*])\*(?!\*)", words):
            assert "FORMULA" not in m, m                                                    # GitHub shows $x$ as text inside *...*, but not $`x`$


@pytest.mark.parametrize("name", [f.name for f in PAGES])
def test_names_in_the_text_exist(name):
    modules = {p.stem for p in (ROOT / "src" / "halo").glob("*.py")}
    for q in re.findall(r"`([a-z_0-9]+)\.([A-Za-z_][\w.]*)[^`]*`", TEXT[name]):
        if q[0] in modules and not (q[0] == "docs" or q[1] in ("py", "md")):
            obj = importlib.import_module(f"halo.{q[0]}")
            for part in q[1].split("."):
                if part == "py":
                    break
                ok = hasattr(obj, part) or part in getattr(obj, "__dataclass_fields__", {}) or part in getattr(obj, "__annotations__", {})
                assert ok, ".".join(q)
                if not hasattr(obj, part):
                    break
                obj = getattr(obj, part)


def test_reference_is_up_to_date():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import make_api_reference as ref
    finally:
        sys.path.pop(0)
    now = re.findall(r"^ *- (?:class )?`(\w+)", ref.build(), re.M)
    assert now == re.findall(r"^ *- (?:class )?`(\w+)", TEXT["reference.md"], re.M), "run python tools/make_api_reference.py"


# ------------------------------------------------------------------ the equations
MU = C.GM["EARTH"]


def test_an_orbit_of_the_jpl_catalogue_has_its_constants_here():
    """(1.17) and (3.9): Jacobi constant and stability index of a record of JPL's catalogue of periodic orbits."""
    x0 = [-4.1456184803140111E-01, 0, 9.0753120433295065E-01, -1.1555581216266303E-12, 1.4076145460136695, 3.9979936124406781E-13]
    m = CR3BP(mu=1.215058560962404e-02)
    o = cr3bp.PeriodicOrbit(model=m, x0=np.array(x0), period=3.1233143922761588)
    assert m.jacobi(np.array(x0)) == pytest.approx(1.9516273085815472E-01, abs=1e-12)
    nu = max(abs(np.linalg.eigvals(o.monodromy)))
    assert 0.5 * (nu + 1 / nu) == pytest.approx(2.4340572681337468E+02, rel=1e-6)


def test_lambert_against_kepler():
    """Section 6.2: the velocities of `lambert` lead from the first position to the second one in the given time."""
    rng = np.random.default_rng(4)
    for _ in range(300):
        r1, r2 = rng.normal(size=3), rng.normal(size=3)
        tof = 10 ** rng.uniform(-0.5, 1.5)
        for v1, v2 in zip(*lambert(r1, r2, tof, 1.0, maxrev=1)):
            r, v = kepler(r1, v1, tof, 1.0)
            size = np.linalg.norm(r2) + np.linalg.norm(v2)
            assert np.linalg.norm(np.ravel(r) - r2) < 1e-7 * size and np.linalg.norm(np.ravel(v) - v2) < 1e-7 * size
    with pytest.raises(ValueError):
        lambert([1.0, 0, 0], [2.0, 0, 0], 1.0, 1.0)
    with pytest.raises(ValueError):
        lambert([1.0, 0, 0], [0, 2.0, 0], -1.0, 1.0)


def _orbit_mean(fun, e, n=4000):
    """Mean over time of fun(r / a, nu) on an ellipse."""
    E = 2 * np.pi * (np.arange(n) + 0.5) / n
    r = 1 - e * np.cos(E)
    nu = np.arctan2(np.sqrt(1 - e * e) * np.sin(E), np.cos(E) - e)
    return float(np.mean(fun(r, nu) * r))


def test_means_of_the_oblateness():
    """(9.12), (9.15), (11.18): the averaged potentials against the mean over a revolution, and (9.10) from them by (9.9)."""
    e, i, w = 0.3, 1.1, 0.7
    s = lambda nu, i=i: np.sin(i) * np.sin(w + nu)  # noqa: E731
    j2 = lambda e, i: _orbit_mean(lambda r, nu: -(3 * s(nu, i) ** 2 - 1) / (2 * r**3), e)  # noqa: E731
    assert j2(e, i) == pytest.approx((2 - 3 * np.sin(i) ** 2) / (4 * (1 - e * e) ** 1.5), rel=1e-12)
    j3 = _orbit_mean(lambda r, nu: -(5 * s(nu) ** 3 - 3 * s(nu)) / (2 * r**4), e)
    assert j3 == pytest.approx(1.5 * e * np.sin(w) * np.sin(i) * (1 - 1.25 * np.sin(i) ** 2) / (1 - e * e) ** 2.5, rel=1e-12)
    tide = _orbit_mean(lambda r, nu: r**2 * (1 - 3 * s(nu) ** 2), e)
    assert tide == pytest.approx(1 + 1.5 * e * e - 1.5 * np.sin(i) ** 2 * (1 - e * e + 5 * e * e * np.sin(w) ** 2), rel=1e-12)
    # the rates: units a = n = 1, J2 R^2 = 1
    h, k = 1e-4, np.sqrt(1 - e * e)
    Ri, Re = (j2(e, i + h) - j2(e, i - h)) / (2 * h), (j2(e + h, i) - j2(e - h, i)) / (2 * h)
    node, peri, mean = Ri / (k * np.sin(i)), k / e * Re - Ri / (k * np.tan(i)), 6 * j2(e, i) - (1 - e * e) / e * Re
    body = orbit.Body.get("EARTH")
    a = 9000.0
    n = np.sqrt(body.mu / a**3)
    got = np.array(orbit.secular_rates(a, e, i, body)) - [0, 0, n]
    assert np.allclose(got, n * body.J2 * (body.R_ref / a) ** 2 * np.array([node, peri, mean]), rtol=1e-6)


def test_frozen_orbits():
    """(9.14) and (11.17)."""
    b = orbit.Body.get("EARTH")
    e, w = orbit.frozen_eccentricity(7100.0, 1.7, b)
    assert e * np.sign(np.sin(w)) == pytest.approx(-b.J3 / (2 * b.J2) * b.R_ref / 7100.0 * np.sin(1.7), rel=1e-9)
    d = cislunar.elfo_design(inc_deg=56.0)
    assert d["kozai_frozen_e"] == pytest.approx(np.sqrt(1 - 5 / 3 * np.cos(np.radians(56.0)) ** 2), rel=1e-12)


def test_eclipse_and_visibility():
    """(9.18) and (9.20) against a count of points on the orbit."""
    b, a = orbit.Body.get("EARTH"), 7300.0
    th = np.linspace(-np.pi, np.pi, 2_000_001)
    for beta in (0.0, 30.0, 55.0, 75.0):
        q = np.radians(beta)
        cos_psi = np.cos(q) * np.cos(th)
        share = np.mean((cos_psi > 0) & (a * np.sqrt(1 - cos_psi**2) < b.R))
        minutes = share * 2 * np.pi * np.sqrt(a**3 / b.mu) / 60
        assert orbit.cylindrical_eclipse_minutes(a, beta, b) == pytest.approx(minutes, abs=1e-3)
    lon, lat = orbit.visibility_circle(20.0, 10.0, 800.0, 7.0, b.R)[:2]
    unit = lambda lo, la: np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)  # noqa: E731
    up = unit(np.radians(10.0), np.radians(20.0))
    d = (b.R + 800.0) * unit(np.radians(lon), np.radians(lat)) - b.R * up
    assert np.allclose(np.degrees(np.arcsin(d @ up / np.linalg.norm(d, axis=1))), 7.0, atol=1e-9)


def test_relative_motion():
    """(9.26) solves (9.25)."""
    n, x0 = 1.1e-3, np.array([0.3, -1.0, 0.2, 1e-4, -5e-4, 2e-4])
    t, h = np.array([500.0, 4000.0]), 0.5
    a, b, c = (orbit.cw_propagate(x0, n, t + d) for d in (-h, 0.0, h))
    acc = (c[:, 3:] - a[:, 3:]) / (2 * h)
    want = np.stack([2 * n * b[:, 4] + 3 * n * n * b[:, 0], -2 * n * b[:, 3], -n * n * b[:, 2]], axis=1)
    assert np.allclose(acc, want, atol=1e-12) and np.allclose((c[:, :3] - a[:, :3]) / (2 * h), b[:, 3:], atol=1e-10)


def test_ellipsoid_and_polyhedron():
    """Theorems 9.5 and 9.6 against the attraction of many points inside the body."""
    mu, axes, p = 2.0, np.array([2.0, 1.5, 1.0]), np.array([3.0, 1.0, 2.0])
    k = 160
    g = (np.arange(k) + 0.5) / k * 2 - 1
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    pull = lambda Q: np.mean((Q - p) / np.linalg.norm(Q - p, axis=1)[:, None] ** 3, axis=0)  # noqa: E731
    inside = X[np.sum(X**2, axis=1) < 1] * axes
    assert np.allclose(proximity.triaxial_ellipsoid_accel(p, mu, *axes), mu * pull(inside), rtol=1e-3)
    # a box with the edges 4, 3, 2 as twelve triangles
    v = np.array([[x, y, z] for x in (-2, 2) for y in (-1.5, 1.5) for z in (-1, 1)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    r = proximity.polyhedron_gravity(p, v, f, 2000.0)
    gm = proximity.G_KM * 2000e9 * 24.0
    assert r["volume_km3"] == pytest.approx(24.0) and abs(r["solid_angle_sum"]) < 1e-9
    assert np.allclose(r["accel"], gm * pull(X * axes), rtol=1e-4)
    assert proximity.polyhedron_gravity([0.3, 0.2, 0.1], v, f, 2000.0)["solid_angle_sum"] == pytest.approx(4 * np.pi)


def test_longitude_drift_of_a_geostationary_orbit():
    """(9.35) from the change of the mean motion by the force (9.34)."""
    a, lon = 42164.17, 30.0
    n = np.sqrt(MU / a**3)
    r = orbit.geo_east_west(lon, a)
    f = -6 * MU * C.RADIUS["EARTH"] ** 2 * orbit.J22_EARTH / a**4 * np.sin(2 * np.radians(lon - orbit.LAMBDA22_DEG))
    value = next(v for k, v in r.items() if "acc" in k or "ddot" in k)
    assert np.degrees(-3 * f / a) * 86400.0**2 == pytest.approx(value, rel=5e-3), r
    assert n > 0


def test_rotating_frame_of_two_bodies():
    """Theorem 10.2, and (10.9) against the way through inertial axes when the orbits are circles in one plane."""
    spice.load_default()
    et = spice.utc2et("2028-03-01")
    A = synodic.axes_of("EM", et)
    dC = (synodic.axes_of("EM", et + 10).C - synodic.axes_of("EM", et - 10).C) / 20
    W = -dC @ A.C.T
    assert np.allclose([W[2, 1], W[0, 2], W[1, 0]], A.omega, atol=1e-13)
    c = synodic.circular()
    x, th, h = np.array([1.1, 0.05, 0.02, 0.03, -0.2, 0.1]), 0.8, 1e-5
    # the state a time h later in frame 1 moves on by its velocity, and the angle by h (1/t1 - 1/t2)
    at = lambda s: c.forward(np.r_[x[:3] + s * x[3:] / c.t1, x[3:]], th + s * (1 / c.t1 - 1 / c.t2))[:3]  # noqa: E731
    assert np.allclose((at(h * c.t2) - at(-h * c.t2)) / (2 * h), c.forward(x, th)[3:], atol=1e-8)
    assert np.allclose(c.back(c.forward(x, th), th), x, atol=1e-12)


def test_table_error_is_below_its_bound():
    """Theorem 10.4 for a circular motion, whose derivatives are known."""
    w, H = 2 * np.pi / (6 * 86400.0), 86400.0
    src = lambda body, t: np.stack([np.cos(w * t), np.sin(w * t), 0 * t], axis=1)  # noqa: E731
    for N in (4, 6, 8):
        T = spice.EphemerisTable(["X"], "O", 0.0, 10 * H, H, ncoef=N, source=src, slot=5)
        t = np.linspace(0, 10 * H, 5001)[:-1]
        err = np.abs(T.eval("X", t)[:, :3] - src("X", t)).max()
        bound = 2 * (H / 4) ** N * w**N / np.prod(np.arange(1, N + 1))
        assert 0.3 * bound < err <= bound * (1 + 1e-6)


def test_hyperbola_with_a_given_asymptote():
    """Theorem 11.2 for a wide range of distances and speeds."""
    rng = np.random.default_rng(1)
    for _ in range(500):
        r, s = rng.normal(size=3), rng.normal(size=3)
        r *= 10 ** rng.uniform(4, 6) / np.linalg.norm(r)
        s *= 10 ** rng.uniform(-1, 1) / np.linalg.norm(s)
        (v,) = departure.hyperbola_through_point(r, s)
        assert np.linalg.norm(departure.vinf_of(r, v) - s) < 1e-9 * np.linalg.norm(s)
        b = _asymptote_b(r, s)
        assert np.linalg.norm(np.cross(r, v)) ** 2 / MU == pytest.approx(MU / (s @ s) * b * b, rel=1e-9)
    assert departure.hyperbola_through_point([7000.0, 0, 0], [2.0, 0, 0]) == []


def _asymptote_b(r, s):
    """b of (11.10)."""
    R, V = np.linalg.norm(r), np.linalg.norm(s)
    th, a = np.arccos(r @ s / (R * V)), MU / V**2
    return (R * np.sin(th) + np.sqrt((R * np.sin(th)) ** 2 + 4 * a * R * (1 - np.cos(th)))) / (2 * a)


def test_departure_relative_to_the_home_body():
    """(11.3): the velocity from the body in axes that do not turn, by differences, and (11.4)."""
    m = CR3BP.system("earth-moon")
    home = orbit_transfer.Home(m)
    x = np.array([0.02, 0.03, 0.01, 1.0, -2.0, 0.5])
    turn = lambda t: np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])  # noqa: E731
    at = lambda t: turn(t) @ (x[:3] + t * x[3:] - home.center)  # noqa: E731
    assert np.allclose(home.relative(x)[1], (at(1e-6) - at(-1e-6)) / 2e-6, atol=1e-8)
    rk, w = C.RADIUS["EARTH"] + 185.0, 10.9
    assert home.departure(rk, w) == pytest.approx(w - np.sqrt(home.gm / rk), abs=2e-4)


def test_closest_point_and_entry():
    """(11.14) and (11.15)."""
    s = np.array([3.0, -2.0, 1.0])
    q = refine.periapsis_from_bplane(s, 6800.0, 0.4, MU)
    assert abs(q[:3] @ q[3:]) < 1e-8 and np.linalg.norm(q[:3]) == pytest.approx(6800.0)
    # far back in time the velocity is the asymptotic one
    v = kepler(q[:3], q[3:], -4e8, MU)[1]
    assert np.allclose(np.ravel(v), s, atol=1e-3)
    x = refine.entry_interface_state(s, 6500.0, -9.0, 0.4, MU)[0]
    r, u = x[:3], x[3:]
    assert np.linalg.norm(r) == pytest.approx(6500.0, rel=1e-9)
    assert np.degrees(np.arcsin(r @ u / np.linalg.norm(r) / np.linalg.norm(u))) == pytest.approx(-9.0, abs=1e-6)


def test_nearest_trajectory_satisfies_equation_3_29():
    m = CR3BP.system("earth-moon")
    t = np.linspace(0.0, 2.0, 6)
    Z = propagate(m, [1.12, 0.0, 0.02, 0.0, 0.18, 0.0], 0.0, 2.0, t_eval=t).x
    Z0 = Z + np.random.default_rng(2).normal(0, 1e-3, Z.shape)
    r = model_change.nearest(m, Z0, t)
    assert r["converged"] and np.abs(r["gaps"]).max() < 1e-9
    free = np.zeros(0, int)
    G, run = model_change._gaps(m, r["Z"], r["t"], free)
    D = model_change._system(m, r["Z"], r["t"], run, free, [0, 5])[0].toarray()
    d = np.r_[(r["Z"] - Z0).ravel(), (r["t"] - t)[1:-1]]
    rest = d - D.T @ np.linalg.lstsq(D.T, d, rcond=None)[0]                  # the part of the distance along the solutions
    assert np.linalg.norm(rest) < 0.02 * np.linalg.norm(d)


def _transition_nodes():
    from halo import ephemeris_system, shooting
    m = CR3BP.system("earth-moon")
    et0 = spice.utc2et("2028-03-10")
    x, _, _ = shooting.patch_points(m, [1.12, 0.0, 0.02, 0.0, 0.18, 0.0], 0.0, 3.0, 5)
    eph = ephemeris_system.model("earth-moon", m, et0, 20.0)
    return m, eph, x, np.linspace(0.0, 3.0, 6), et0


def test_nodes_of_the_transition_follow_equation_3_20():
    from halo.ephemeris_system import time_unit
    from halo.shooting import cr3bp_to_ephemeris
    m, eph, x, tau, et0 = _transition_nodes()
    states, times = cr3bp_to_ephemeris(m, eph, x, tau[:-1], et0)
    for s, q, xi, k in zip(eph.to_dim(states), eph.et(times), x, tau):
        assert q == pytest.approx(et0 + k * time_unit(m), abs=1e-5)
        rv = spice.state("MOON", q, "EARTH", "J2000")
        R, V = rv[:3], rv[3:]
        A = (spice.state("MOON", q + 60, "EARTH", "J2000")[3:] - spice.state("MOON", q - 60, "EARTH", "J2000")[3:]) / 120
        L, h = np.linalg.norm(R), np.cross(R, V)
        ex, ez = R / L, h / np.linalg.norm(h)
        D = np.array([ex, np.cross(ez, ex), ez])
        w = np.array([L * (A @ ez) / np.linalg.norm(h), 0.0, np.linalg.norm(h) / L**2])
        assert np.allclose(s[:3], m.mu * R + L * D.T @ xi[:3], atol=1e-2)
        assert np.allclose(s[3:], m.mu * V + D.T @ (L * w[2] * xi[3:] + V @ ex * xi[:3] + np.cross(w, L * xi[:3])), atol=1e-6)


def test_count_of_unknowns_and_equations_of_the_transition():
    """Section 3.9: 8 N unknowns, 7 N - 6 equations, and the step (3.21) is the shortest one."""
    from halo.ephemeris_system import time_unit
    from halo.shooting import MultipleShooting, cr3bp_to_ephemeris
    m, eph, x, tau, et0 = _transition_nodes()
    states, times = cr3bp_to_ephemeris(m, eph, x, tau[:-1], et0)
    T = np.diff(eph.tau(et0 + tau * time_unit(m)))
    s = MultipleShooting(eph, states, times, T, free_epochs=True, fix_first_epoch=True)
    F, D, _ = s.residual(s.pack(states, T, times), want_jac=True)
    D, N = D.toarray(), len(T)
    assert D.shape == (7 * N - 6, 8 * N) and np.linalg.matrix_rank(D) == 7 * N - 6
    from halo import solvers
    assert np.allclose(solvers._step(D, F), -D.T @ np.linalg.solve(D @ D.T, F), atol=1e-9)


def test_homotopy_is_linear_in_the_right_side_3_22():
    _, eph, x, tau, _ = _transition_nodes()
    y, f = np.r_[x[0, :3] + [0.1, 0.2, 0.3], x[0, 3:]], {}
    for e in (0.0, 0.3, 1.0):
        eph.eps = e
        f[e] = eph.f(0.1, y)
    assert np.allclose(f[0.3], 0.7 * f[0.0] + 0.3 * f[1.0], rtol=0, atol=1e-13) and not np.allclose(f[0.0], f[1.0], rtol=0, atol=1e-6)


def test_phase_angles_of_the_moon_and_the_sun_3_23():
    """The constants of the source against DE440, over ten years."""
    t = np.arange(0.0, 3650.0, 0.25)
    et = spice.utc2et("2025-01-01") + t * 86400
    moon, sun = (spice.state(b, et, "EARTH", "J2000") for b in ("MOON", "SUN"))
    tstar = 27.321661 / (2 * np.pi)
    dist = np.linalg.norm(moon[:, :3], axis=1)
    a = 0.9915 * t / tstar
    c0, c1, c2 = np.linalg.lstsq(np.column_stack([np.ones_like(a), np.cos(a), np.sin(a)]), dist, rcond=None)[0]
    assert c0 == pytest.approx(385000, rel=2e-3) and np.hypot(c1, c2) == pytest.approx(20905, rel=2e-2)
    ex = moon[:, :3] / dist[:, None]
    ez = np.cross(moon[:, :3], moon[:, 3:])
    ey = np.cross(ez / np.linalg.norm(ez, axis=1)[:, None], ex)
    angle = np.unwrap(np.arctan2(np.sum(sun[:, :3] * ey, 1), np.sum(sun[:, :3] * ex, 1)))
    assert np.polyfit(t / tstar, angle, 1)[0] == pytest.approx(-0.9250, rel=1e-3)
    assert 1 / (1 / 27.55455 - 1 / 29.530589) == pytest.approx(412, abs=0.5)
    from halo.ephemeris_system import SYSTEMS, time_unit                       # the unit of (3.20), and the one of the other systems
    from halo.models import CR3BP
    for name in SYSTEMS:
        m = CR3BP.system(name)
        assert time_unit(m) == (pytest.approx(tstar * 86400, rel=1e-12) if name == "earth-moon" else m.tstar)


def test_brouwer_mapping_removes_the_oscillation():
    """Section 9.4: the way there and back, to first order in J2."""
    b = orbit.Body.get("EARTH")
    x = np.array([9000.0, 0.1, 1.0, 0.5, 1.0, 2.0])
    back = elements.brouwer_mean_to_osculating(elements.osculating_to_brouwer_mean(x, b.J2, b.R_ref), b.J2, b.R_ref)
    assert np.allclose(back, x, rtol=2e-5)
