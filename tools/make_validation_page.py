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

Compared with the source itself, at the equations, sections, tables and figures that the texts name: every work in the lists of references at the end of the chapters of the guide, except those marked there with a dagger (†), and, for the
application, Betts (1998), Froeschlé and others (1997), Gómez and others (2004), Grebow and others (2008), Haro and Mondelo (2021), Hénon (1969, 1970), Howell and others (1997), Jorba and Villanueva (1997), Kumar and others (2025),
Laskar and Robutel (2001), Petropoulos and Longuski (2004), Rein and Spiegel (2015), Ross and Roberts-Tsoukkas (2026) and Ueda (2026).

These are cited, but their text was not available for the comparison. In the guide and in the application: Montenbruck and Gill (2000); Pines (1973); Kahan and Li (1997), except for the file with their coefficients; Fehlberg (1968); Howell (1984), beyond its first page;
Olikara and Scheeres (2012); Jorba (2001); Edelbaum (1961); Sims and Flanagan (1999); Landau and others (2022); Clohessy and Wiltshire (1960); and Van Oosterom and Strackee (1983). In the application or the program alone: Vallado; Hairer, Lubich and Wanner;
Capitaine and others (2003); McCarthy and Luzum (2003); the IERS Conventions; and CCSDS 502.0-B. They are named for credit. The equations were checked against another source, by derivation, or
with the numbers of an independent program, such as ERFA for the orientation of the Earth.

## Limits

- The three-body pages use circular orbits of the two bodies. Model fidelity shows how far a trajectory drifts from that in the elliptic problem, with the Sun, and with the DE440 ephemeris.
- The Earth–Moon problem has the units of JPL's orbit catalogue, 389,703 km and 382,981 s, so its month has 27.85 days. Periods in days are 1.9 % longer than with the mean month of 27.32 days: the orbit in 9:2 resonance has 6.70 days here and about 6.56 in papers on the Gateway. In the units of the problem they are the same. `CR3BP(mu, lstar, tstar)` takes others.
- Interplanetary transfers are patched conics; the refinement with the ephemeris is under More options.
- Moon tours use circular coplanar orbits of the moons and instantaneous flybys. Below an excess speed of about 2 km/s this is not adequate, and the three-body tools of the page apply.
- The cost of station-keeping is an estimate that depends on the error model. Two targets agree with Parker and Anderson (2013) in the table above. Table 5.1 of Muralidharan (2021), for a near-rectilinear halo orbit, was compared as well: of five annual costs two agreed to 0.014 m/s and three differed by 9 to 28 %. The orbit (perilune radius of 3,200 km there, 3,293 km here) and the error model are not the same, and the reason for the whole difference is not known. That comparison is no longer in the tables.
- Halo does not regularise the equations of motion. Table I of Howell and Breakwell (1984), six halo orbits about L3 for $\\mu = 0.96$ that pass close to the primary, was tried and is not in the tables: one orbit agrees to the printed six decimals, three to about three decimals, and two do not converge from the printed state. For one of these two the printed state and the printed Jacobi constant do not agree with each other.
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
    rest = (f"The other {n - ok} are marked, and the text above their table says what is known about them." if n > ok else
            "Two comparisons that are not in the tables are described under [Limits](#limits).")
    text = HEAD + (f"{ok} of {n} numbers agree within the difference in the last column, which comes from the printed digits, the accuracy of the source, or the scatter of a "
                   f"simulation. {rest}\n\n") + "".join(out) + TAIL
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT}: {ok} of {n}")


if __name__ == "__main__":
    main()
