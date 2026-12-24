# halo against ESA GODOT

Propagation cases run in halo and in ESA GODOT 1.20.1 (`esa-godot`, conda env
`spacefd`) from the same initial states, with the same ephemeris file
(`kernels/de440s.bsp`) and the same GM values, so the differences come from the
integrators and the force-model code.

    python tools/godot_compare/make_cases.py                     # halo env: cases -> tests/data/godot_cases.json
    conda run -n spacefd python tools/godot_compare/run_godot.py # GODOT -> tests/data/godot_reference.json
    python tools/godot_compare/compare.py                        # halo env: table + docs/figures/godot_comparison.png
    pytest tests/test_godot_compare.py                           # offline: needs neither GODOT nor mission kernels

| Case | halo model | GODOT model |
| --- | --- | --- |
| kepler_leo | `TwoBody` (DOP853, rtol 1e-13) | Earth point mass |
| j2_leo | `EphemerisNBody`, J2 about ICRF z | eigen05c field, degree 2 order 0, on ICRF axes |
| geo_moon_sun | `EphemerisNBody`, Moon and Sun | point masses, BCRS, no relativity |
| geo_full | J2 + Moon + Sun | same, plus GODOT's figure term (below) |
| nrho_capstone | Moon-centred, Earth and Sun (CAPSTONE state from its kernel) | same |
| helio_earth_mars | Sun-centred, Earth, Moon, Venus, Mars and Jupiter barycentres | same |

GODOT runs `cosmos.BallisticPropagator` at tolerance 1e-12. `reference_scipy.py`
is an independent SciPy DOP853 implementation of the GEO cases. It explained
the one modelling difference found: GODOT accelerates the Earth's centre by the
third bodies' pull on its J2 field (Newton's third law). halo now includes the
term too (`EphemerisNBody(figure=True)`, the default), and the case agrees to
3 mm.
