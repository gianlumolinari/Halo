# SPICE kernels

Default kernel set (`halo.spice.load_default()`):

| File | Content | Source |
| --- | --- | --- |
| de440s.bsp | Planetary ephemeris DE440 (short, 1849–2150) | NAIF generic_kernels/spk/planets |
| naif0012.tls | Leap seconds | NAIF generic_kernels/lsk |
| pck00011.tpc | IAU rotation models and radii | NAIF generic_kernels/pck |

Binary kernels are not committed (see .gitignore). GM values come from
`halo.constants.GM` (DE440) unless a GM kernel is loaded.

`halo kernels fetch` downloads them (32 MB). `halo kernels fetch tours/<name>` downloads the optional files for the
JUICE tour of the Moon tours page: the JUICE reference trajectory CReMA 5.2, the ephemeris of the Galilean moons it was
designed on, and its GM values (ESA SPICE Service).
