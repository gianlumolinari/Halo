# Halo against REBOUND

[REBOUND](https://rebound.readthedocs.io) (Rein and Liu, A&A 537 (2012) A128) is an N-body code with its own symplectic
integrators (leapfrog, WHFast: Rein and Tamayo, MNRAS 452 (2015) 376) and a 15th-order one with adaptive steps (IAS15:
Rein and Spiegel, MNRAS 446 (2015) 1424). It is not part of Halo and not needed to run it.

    python tools/rebound_compare/make_cases.py                   # Halo's environment: cases -> tests/data/rebound_cases.json
    <env with rebound> python tools/rebound_compare/run_rebound.py    # answers -> tests/data/rebound_reference.json
    python tools/rebound_compare/make_cases.py --checks          # Halo's environment: the numbers for the page -> src/halo/data/checks_rebound.json
    pytest tests/test_rebound.py                                 # needs neither REBOUND nor mission kernels

| Case | Halo | REBOUND | What it tests |
| --- | --- | --- | --- |
| kepler_2, kepler_4 | leapfrog, Yoshida 4 | leapfrog of order 2 and 4 | the same steps, so only rounding may differ |
| kepler_6, kepler_8 | the same composition with REBOUND's weights | leapfrog of order 6 and 8 | as above; Halo's own methods of these orders have other weights |
| hilda | Wisdom-Holman in turning axes | WHFast in space, Jupiter's circle included | the same steps in other coordinates |
| dro, halo | DOP853 in the three-body problem | IAS15, three bodies in space | the equations of motion of the three-body problem |
| oterma | DOP853, planets from DE440 | IAS15, all planets integrated | the n-body model, with a pass of Jupiter at 0.1 au |
