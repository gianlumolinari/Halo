"""The Reproduce a paper and Missions pages. The published values are asserted in test_checks.py."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from halo import checks, papers



@pytest.mark.parametrize("key", list(papers.PAPERS))
def test_every_paper_is_compared_with_its_printed_numbers(key):
    p = papers.PAPERS[key]
    r = papers.compute(key)
    assert p.checks and all(c in checks.CHECKS for c in p.checks)
    assert len(r["rows"]) >= 4 and all(q.ok for q in r["rows"])
    assert r["plots"] and all(q["lines"] or q["points"] for q in r["plots"])
    for q in r["plots"]:
        assert "$" not in "".join([q["title"], q["xlabel"], q["ylabel"], *(c["name"] for c in q["lines"] + q["points"])])      # plots do not typeset LaTeX
        for c in q["lines"] + q["points"]:
            assert len(c["x"]) == len(c["y"]) > 0 and np.isfinite(c["x"]).all() and np.isfinite(c["y"]).all()


@pytest.mark.parametrize("key", list(papers.PAPERS))
def test_every_paper_is_complete(key):
    p = papers.PAPERS[key]
    assert p.question.endswith("?") and len(p.background) >= 3 and len(p.steps) >= 4 and p.symbols and p.further
    assert len(p.equations) >= 5 and sum(bool(e.number) for e in p.equations) >= 3


def _reference(name):
    return json.loads((Path(__file__).parent / "data" / name).read_text(encoding="utf-8"))


def test_printed_values_are_those_of_the_reference_files():
    """tests/data/paper_*.json were transcribed from the papers; the values that Halo shows as published must equal them.
    The file of Koon et al. is klmr_sun_jupiter_c3037.json, which Halo reads itself."""
    from halo import discovery, endgame
    pub = {k: {r.quantity: r.published for r in checks.run(k)} for k in ("ross_2025", "campagnola_costs", "campagnola_europa", "zimovan_2020", "broucke_1968")}

    ref = _reference("paper_ross_2025.json")
    assert set(ref["cyclers"]) == {"%d,%d" % k for k in discovery.ROSS_AAS_25_621_BENCHMARKS}
    unit = ref["month_days"] / (2 * np.pi)
    for (a, b), v in discovery.ROSS_AAS_25_621_BENCHMARKS.items():
        r = ref["cyclers"][f"{a},{b}"]
        assert (v["paper"]["C"], v["paper"]["T"], v["paper"]["width_km"]) == (r["C_stable"], r["T"], r["dpm_km"])
        assert (pub["ross_2025"][f"({a},{b}): Jacobi constant"], pub["ross_2025"][f"({a},{b}): period"]) == (r["C_stable"], r["T"])
        assert v["paper"]["T_days"] == pytest.approx(r.get("T_days", r["T"] * unit), abs=6e-5) == pytest.approx(r["T"] * unit, abs=6e-5)

    ref = _reference("paper_campagnola_2010.json")
    assert {"-".join(k): list(v) for k, v in endgame.TABLE_1.items()} == ref["table_1"]
    assert {k: [m.mu, m.a, m.v, m.r_orbit] for k, m in endgame.TABLE_A2.items()} == ref["table_A2"]
    for k, v in ref["table_1"].items():
        name = k.replace("-", " to ")
        assert (pub["campagnola_costs"][name + ", least"], pub["campagnola_costs"][name + ", largest"]) == tuple(v[:2])
    e = ref["europa"]
    assert list(pub["campagnola_europa"].values()) == [*e["dv_m_s"], e["total_m_s"], e["v_inf_end_km_s"], e["days"]]

    ref = _reference("paper_zimovan_2020.json")
    assert list(pub["zimovan_2020"].values()) == [ref["max_stability_index_nrho"], ref["stability_index_at_bifurcation"], *ref["perilune_km"].values()]

    ref = _reference("paper_broucke_1968.json")
    assert {n: list(v) for n, *v, _i in checks.BROUCKE_LINES} == ref["orbits"]
    assert checks.broucke_model().mu == ref["mu_tables"]
    assert list(pub["broucke_1968"].values())[:5] == list(ref["L1"].values())


@pytest.mark.parametrize("klass,dC,ds", [((1, 1), -1e-8, 1e-7), ((2, 1), -1e-10, 1e-8), ((3, 1), -1e-4, 1e-5), ((3, 2), -1e-6, 1e-6), ((3, 3), 2e-4, 2e-5)])
def test_stable_cyclers_are_found_without_the_printed_values(klass, dC, ds):
    """Start from an unstable member at another energy, follow the family, and locate the orbit with nu = 0 in its stable window."""
    from halo import discovery as D
    b, o = D.ROSS_AAS_25_621_BENCHMARKS[klass], D.ross_benchmark(klass)
    s = D.system_data(o.model)
    seed = D.measure(s, *D.solve_at_energy(s, b["x0"], o.C + dC, b["half"], np.sign(b["vy0"])))
    assert abs(seed.nu) > 1
    fam = D.follow(seed, n=200, ds=ds)
    mid = min((w["mid"] for w in fam.windows), key=lambda q: abs(q.C - o.C))
    assert abs(mid.nu) < 1e-4
    assert mid.C == pytest.approx(b["paper"]["C"], abs=3e-6) and 2 * mid.half == pytest.approx(b["paper"]["T"], abs=1.6e-3)


def test_costs_of_all_transfers_of_the_table():
    """The four parts of the cost, not only their sum, as printed in Table 1 of Campagnola and Russell."""
    from halo import endgame as E
    for (a, b), t in E.TABLE_1.items():
        c = E.transfer_costs(E.TABLE_A2[a], E.TABLE_A2[b])
        got = [c[k] for k in ("dv_min", "dv_max", "escape", "begin", "end", "capture")]
        tol = 0.0086 if (a, b) == ("Tethys", "Enceladus") else 0.0051          # GM of Enceladus is printed as 7: see halo.checks
        assert np.allclose(got, t, rtol=0, atol=tol), (a, b, got, t)
    assert len(E.TABLE_1) == 16


def test_smallest_useful_v_infinity_of_every_moon():
    """Table A2 of Campagnola and Russell prints the root of Eq. 9 for each moon, outside and inside its orbit."""
    from halo import endgame as E
    ref = _reference("paper_campagnola_2010.json")["table_A2_v_inf_bar_km_s"]
    assert set(ref) == set(E.TABLE_A2)
    for k, (ext, inn) in ref.items():
        m = E.TABLE_A2[k]
        assert E.efficient_vinf(m, True) * m.v == pytest.approx(ext, abs=6e-4) and E.efficient_vinf(m, False) * m.v == pytest.approx(inn, abs=6e-4), k


def test_second_manoeuvre_at_europa_is_on_the_4_3_resonance():
    """Fig. 9 of Campagnola and Russell calls it 5:4; only 4:3 gives the printed cost and the printed speed after it."""
    from halo import endgame as E
    ref, eu = _reference("paper_campagnola_2010.json")["europa"], E.TABLE_A2["Europa"]
    v, after = ref["v_inf_start_km_s"] / eu.v, []
    for (n, m), k, dv in zip(ref["resonances"], (1, 0, 0), ref["dv_m_s"]):
        r = E.vilm(v, n, m, k)
        assert r["dv"] * eu.v * 1e3 == pytest.approx(dv, abs=0.6)
        v = r["v_low"]
        after.append(v * eu.v)
    assert after == pytest.approx(ref["v_inf_after_km_s"], abs=0.0051)
    other = E.vilm(after[0] / eu.v, 5, 4, 0)
    assert other["dv"] * eu.v * 1e3 > 100 and other["v_low"] * eu.v < 1.0


def test_gain_function_of_the_endgame():
    """The polynomial form printed in the paper equals r_A - V_A of the tangent orbit, which Halo uses."""
    from halo.endgame import gamma
    for v in (0.02, 0.1, 0.3):
        for s, ext in ((1, True), (-1, False)):
            printed = v * (v**3 + 3 * s * v**2 - v - 7 * s) / (v**3 + 3 * s * v**2 + v - s)
            assert gamma(v, ext) == pytest.approx(printed, rel=1e-12)


def test_page_shows_text_figure_and_comparison(window):
    from halo.gui.papers_page import SETUP
    p = window.page["PapersPage"]
    window.show_page(p)
    for key, paper in papers.PAPERS.items():
        p.show_paper(key)
        p.compute()
        text = p.text.toPlainText()
        assert paper.title in text and "Background" in text and "Symbols" in text
        assert "$" not in text and p.text.source().count("$$") == 2 * len(paper.equations)      # every formula is typeset
        assert p.result["key"] == key and p.table.rowCount() == len(p.result["rows"])
        assert "all within" in p.state.text()
    assert set(SETUP) == set(papers.PAPERS)


@pytest.mark.parametrize("key", list(papers.PAPERS))
def test_paper_opens_on_the_page_that_computes_it(window, key):
    p = window.page["PapersPage"]
    window.show_page(p)
    p.show_paper(key)
    p.open_page()
    assert type(window.current_page()).__name__ == papers.PAPERS[key].page


# ---- missions
def test_mission_list_is_complete():
    pytest.importorskip("PySide6")
    from halo.gui.missions_page import GROUPS, LAGRANGE, NOTES, SPACECRAFT, model_source
    from halo.mission_kernels import list_mission_kernels
    listed = [k for _n, keys in GROUPS for k in keys]
    assert sorted(listed) == sorted(SPACECRAFT) == sorted(NOTES) and len(set(listed)) == len(listed)
    assert set(list_mission_kernels()) - {"oterma"} <= set(SPACECRAFT) and set(LAGRANGE) <= set(SPACECRAFT)
    for k in SPACECRAFT:
        assert model_source(k) or k in list_mission_kernels(), k


def test_every_mission_opens(window):
    from halo.gui.missions_page import SPACECRAFT
    p = window.page["MissionsPage"]
    window.show_page(p)
    for k in SPACECRAFT:
        p.show_mission(k)
        assert p.key() == k and p.head.text() and p.text.text()
        if p.bundle:
            assert p.phase in p.bundle.phases and p.events.rowCount() == len(p.phase.events)


def test_missions_of_a_body_and_back(window):
    a, p = window.page["SolarSystemAtlasPage"], window.page["MissionsPage"]
    window.show_page(a)
    a.select_body("saturn")
    a.open_missions()
    assert window.current_page() is p and "cassini" in p.keys() and "gaia" not in p.keys()
    p.show_mission("cassini")
    p.atlas()
    assert window.current_page() is a and a._current.key == "saturn"
    a.select_body("pluto")
    assert "mission" in a.btn_flown.text()


def test_design_button_leads_to_a_page(window):
    p = window.page["MissionsPage"]
    for k, page in (("rosetta", "TransferPage"), ("juice", "MoonToursPage"), ("jwst", "CR3BPPage"), ("iss", "OrbitBasicsPage")):
        window.show_page(p)
        p.show_mission(k)
        p.design()
        assert type(window.current_page()).__name__ == page


def test_mission_script_reads_the_trajectory(window, tmp_path):
    import os
    import subprocess
    import sys

    from halo.gui.code_export import code_for
    p = window.page["MissionsPage"]
    window.show_page(p)
    p.show_mission("cassini")
    c = code_for(p)
    (tmp_path / "s.py").write_text(c.halo, encoding="utf-8")
    r = subprocess.run([sys.executable, "s.py"], capture_output=True, text=True, encoding="utf-8", cwd=tmp_path, timeout=120,
                       env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr[-1500:]
    assert "Venus" in r.stdout and np.loadtxt(tmp_path / "cassini.csv", delimiter=",", skiprows=1).shape[1] == 7


def test_session_keeps_what_was_chosen(window, tmp_path):
    a, p, q = (window.page[n] for n in ("SolarSystemAtlasPage", "MissionsPage", "PapersPage"))
    a.select_body("titan")
    p.show_mission("juice")
    p.phases.setCurrentIndex(1)
    phase = p.phases.currentText()
    window.show_page(q)
    q.show_paper("ross")
    f = window._save_session_to(str(tmp_path / "s.halo.json"))
    a.select_body("mars")
    p.show_mission("cassini")
    q.show_paper("broucke")
    window.open_session(f)
    assert (a._current.key, p.key(), p.phases.currentText(), q.paper().key) == ("titan", "juice", phase, "ross")


def test_plots_and_equations_follow_the_theme(window):
    import pyqtgraph as pg

    from halo.gui.tex import image
    q = window.page["PapersPage"]
    window.show_page(q)
    q.show_paper("ross")
    q.compute()
    try:
        for name in ("light", "dark"):
            window.set_theme(name)
            want = pg.mkColor(pg.getConfigOption("foreground"))
            pi = q.plots[0].getPlotItem()
            assert pi.getAxis("left").textPen().color() == want and pi.titleLabel.opts["color"] == pg.getConfigOption("foreground")
    finally:
        window.set_theme("dark")
    dark, light = (image(r"\frac{\mu}{r_2}", c, dpr=1.0) for c in ("#ffffff", "#000000"))
    assert not dark.isNull() and dark.size() == light.size() and dark != light


# ---- LaTeX
def _formulas():
    """Every formula of the papers, the Theory panel and the frames page."""
    import numpy as np

    from halo import rotations as R
    from halo import spice, synodic
    from halo.gui import frames_page, theory
    from halo.gui.papers_page import paper_html
    yield from (paper_html(p) for p in papers.PAPERS.values())
    yield from (theory.theory_html(k) for k in theory.THEORY)
    for c in R.CASES:
        s = R.Sequence.of("321", "αβγ") if c.key == "euler" else R.Sequence(c.turns)
        yield frames_page.lesson_html(c, s, np.radians(c.angles), np.array(c.vector), np.array(c.velocity or (0.0, 0.0, 0.0)), "dark")
        yield frames_page.inverse_html(s.matrix(np.radians(c.angles)), "dark")
    et = spice.utc2et("2028-03-01")
    for old in synodic.FRAMES:
        for new in synodic.FRAMES:
            x = synodic.convert([1.12, 0.03, -0.05, 0.01, 0.17, 0.02], et, "EM", old)
            yield frames_page.date_html(synodic.conversion(x, et, old, new), "2028-03-01", "dark")


def test_every_formula_is_latex_and_can_be_typeset(window):
    """No formula is left in plain characters: outside the dollar signs there are no Greek letters, dots, roots or indices."""
    from halo.gui import tex
    n = 0
    for source in _formulas():
        assert source.count("$") % 2 == 0
        for display, inline in tex._MATH.findall(source):
            b = tex.layout(display or inline)
            assert b.width > 0 and b.height > 0, display or inline
            n += 1
        rest = re.sub(r"<[^>]*>", "", tex._MATH.sub("", source))
        assert not re.search(r"[α-ωΓΔΘΛΞΠΣΦΨΩẋẏżẍÿ₀-₉∞√∂²³]|<sub>", rest), rest
    assert n > 300


def test_matrix_layout():
    """The elements stand in rows and columns, numbers flush right; a matrix inside a formula keeps the baseline."""
    from halo.gui import tex
    one, two = tex.layout(r"\begin{bmatrix}1&2\end{bmatrix}"), tex.layout(r"\begin{bmatrix}1&2\\3&4\end{bmatrix}")
    assert two.height > 1.5 * one.height and abs(two.width - one.width) < 1e-6
    a = tex.layout("-0.123456")
    assert abs(a.width - tex._cell("-0.123456", tex.SIZE).width) < 0.12 * tex.SIZE      # digits one by one: the same width
    assert tex.layout(r"C=\begin{bmatrix}1\\2\end{bmatrix}").up == pytest.approx(tex.layout(r"\begin{bmatrix}1\\2\end{bmatrix}").up)
