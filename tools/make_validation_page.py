"""Write docs/validation.md from halo.checks.

    python tools/make_validation_page.py
"""
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from halo import checks  # noqa: E402
from halo.gui.registry import page_classes  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "validation.md"
HEAD = """# Checks against published numbers

Halo computes each quantity again and compares it with the number printed in the source. The same tables are in the
application, on the page they belong to (**Checks**), and `halo validate` prints them.
This page is written by `tools/make_validation_page.py`; `tests/test_checks.py` asserts the tolerances.

"""
TAIL = """## Comparisons with other software

These are run by the test suite, against stored results or against the other library when it is installed.

| What | Against | Test |
| --- | --- | --- |
| Lambert's problem, up to five revolutions; flybys; the cost of a gravity-assist sequence | pykep 2.6 | `tests/test_mga.py` |
| Direction of the Earth-fixed axes, 2010 to 2028: at most 2 m on the ground | ERFA 2.0 | `tests/test_earth.py` |
| Propagation in the DE440 model: low, geostationary and near-rectilinear halo orbits | ESA GODOT 1.20.1 | `tests/test_godot_compare.py` |
| Eleven flights with DE421, from one day in low Earth orbit to a flyby of the Moon at 100 km and 64 days on a cycler, three of them with sunlight pressure, shadow or a gravity field of degree 4: at most 2.7 m apart, 0.6 m without the 200-day arc about the Sun | NASA GMAT R2026a | `tests/test_gmat.py` |
| Leapfrog, Yoshida, Kahan–Li and Wisdom–Holman steps over 20 to 200 revolutions; a distant retrograde and a halo orbit; comet Oterma past Jupiter, 1950 to 1970 | REBOUND 5.2.5 (leapfrog, WHFast, IAS15) | `tests/test_rebound.py` |
| The path of comet 39P/Oterma, 1910 to 1990 | JPL Horizons | `tests/test_oterma.py` |
| The flybys of the lesson on gravity assists | the trajectories of the missions, from NAIF and JPL Horizons | `tests/test_flyby_lesson.py` |
| Multiple shooting and quasi-periodic orbits: the orbit closes, and a flight stays on the torus | SciPy's DOP853 | `tests/test_correction_page.py`, `tests/test_tori.py` |
| The GMAT scripts that 15 results in the application export, flown in GMAT | NASA GMAT R2026a, where it is installed | `tests/test_gmat.py` |
| Period, stability and size of five of the 20 less common families (butterfly, dragonfly, two axial, one vertical). The others are not in the catalogue: they are only checked to close, or to stay on their torus, with another integrator | JPL's orbit catalogue; SciPy's DOP853 | `tests/test_special_orbits.py` |
| Rotation matrices, all twelve sequences of Euler angles, and launch times into an orbital plane | NAIF SPICE | `tests/test_rotations.py`, `tests/test_halo_v4_research.py` |
| Eclipses of the Sun and the Moon, 2026 to 2030 | NASA Five Millennium catalogue | `tests/test_orbit.py` |
| The flybys of the JUICE reference trajectory | ESA SPICE kernels, CReMA 5.2 | `tests/test_tours_juice.py` |

GMAT and Halo use the same bodies, gravitational parameters and starting state. Four differences were found and are left as they are in GMAT: it reads
planets from an SPK file with a small rotation that changes with time, so the comparison uses its own DE421 file; it leaves out the pull of the Moon and the
Sun on the Earth's oblateness, 0.6 m in ten days on a geostationary orbit, which Halo and GODOT include; it stops within a few microseconds of the time
asked for; and it counts the rotation of a turning gravity field in atomic time, 32 s behind TDB.

## The equations in the theory texts

The equations of every theory text and of the [guide to the library](api/README.md) were compared with the sources that are named next to them, or derived again where the text gives a derivation. The examples of the guide are run by `tests/test_api_guide.py`, which also checks its main equations with numbers. The programs under **Code** are run by `tests/test_code_export.py`, which compares the numbers they print with those on the page: the
Python programs, the ones that use Halo and, where it is installed, the MATLAB ones.

Compared with the source itself, at the equations, sections and figures that the texts name: Curtis (2014), Walter (2018), Battin (1999), Murray and Dermott (2000), Schaub and Junkins (2002), Izzo (2015), Izzo and others (2007), Strange and Longuski (2002), Petropoulos and Longuski (2004),
Campagnola and Russell (2010, both parts), Campagnola and others (2019), Ross and Scheeres (2007), Broucke (1968), Szebehely (1967), Koon and others (2000, 2001, 2002, and the 2022 edition of the book), Parker and Anderson (2013), Zimovan-Spreen and others (2020), Gómez and Mondelo (2001),
Gómez, Marcote and Mondelo (2005), Simó and others (1995), Schilder and others (2005), Baresi and others (2018), Henry and Scheeres (2024), Olikara (2016), Jorba and Nicolás (2020), Muralidharan (2021), Dei Tos and Topputo (2017), Boudad (2022), Carletta and others (2022), Hénon (1969), Wiggins (2003),
Wisdom and Holman (1991), Biscani and Izzo (2021), Bravetti and others (2019), and Wan and van der Merwe (2000).

These are cited, but their text was not available for the comparison: Vallado; Hairer, Lubich and Wanner; Yoshida (1990); Kahan and Li (1997), except for the file with their coefficients; Fehlberg (1968); Jorba and Zou (2005); Howell (1984), beyond its first page; Keller (1977); Stoer and Bulirsch; Olikara and Scheeres (2012);
Jorba (2001); Edelbaum (1961); Sims and Flanagan (1999); Kizner (1961); Nocedal and Wright; Storn and Price (1997); Brest and others (2006); Wales and Doye (1997); Addis and others (2011); Landau and others (2022); Walker and others (1985); Brouwer (1959); Lyddane (1963); Clohessy and Wiltshire (1960); Pines (1973);
Montenbruck and Gill (2000); Werner and Scheeres (1997); Van Oosterom and Strackee (1983); Marsden and others (1973); Capitaine and others (2003); McCarthy and Luzum (2003); the IERS Conventions; and CCSDS 502.0-B. Their methods were checked by derivation, against another of the sources, or by the numbers they give.

## Limits

- The three-body pages use circular orbits of the two bodies. Model fidelity shows how far a trajectory drifts from that in the elliptic problem, with the Sun, and with the DE440 ephemeris.
- The Earth–Moon problem has the units of JPL's orbit catalogue, 389,703 km and 382,981 s, so its month has 27.85 days. Periods in days are 1.9 % longer than with the mean month of 27.32 days: the orbit in 9:2 resonance has 6.70 days here and about 6.56 in papers on the Gateway. In the units of the problem they are the same. `CR3BP(mu, lstar, tstar)` takes others.
- Interplanetary transfers are patched conics; the refinement with the ephemeris is under More options.
- Moon tours use circular coplanar orbits of the moons and instantaneous flybys. Below an excess speed of about 2 km/s this is not adequate, and the three-body tools of the page apply.
- Rocket capacities are the published ones, interpolated between the published energies and never extrapolated.
- Halo is not flight software.
"""


def number(v, digits):
    return f"{v:,.{digits}f}"


def main():
    names = {c.__name__: c.title for _, pages in page_classes() for c in pages}
    out, n, ok = [], 0, 0
    for c in checks.CHECKS.values():
        rows = checks.run(c.key)
        n += len(rows)
        ok += sum(bool(r.ok) for r in rows)
        out.append(f"## {c.title}\n\nPage: {names[c.page]}. Source: {c.source}.\n\n{c.what}\n\n"
                   "| Quantity | Published | Halo | Difference | Allowed |\n| --- | ---: | ---: | ---: | ---: |\n"
                   + "".join(f"| {r.quantity}{f' [{r.unit}]' if r.unit else ''} | {number(r.published, r.digits)} | "
                             f"{number(r.halo, r.digits)} | {r.difference:+.1e} | {r.tol:.1e}{'' if r.ok else ', **not met**'} |\n" for r in rows) + "\n")
    text = HEAD + (f"{ok} of {n} numbers agree within the difference in the last column, which comes from the printed digits, the accuracy of the source, or the scatter of a "
                   f"simulation. The other {n - ok} are marked, and the text above their table says what is known about them.\n\n") + "".join(out) + TAIL
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT}: {ok} of {n}")


if __name__ == "__main__":
    main()
