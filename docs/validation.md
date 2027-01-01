# Checks against published numbers

This page lists the comparisons that agree within the difference in the last column of each table. That difference comes from the
printed digits, the accuracy of the source, or the scatter of a simulation. Halo computes each quantity again and compares it with the
number printed in the source. The same tables are in the application, on the page they belong to (**Checks**), and `halo validate` prints them.
This page is written by `tools/make_validation_page.py`; `tests/test_checks.py` asserts the tolerances.

## Drift of an orbit due to J₂

Page: Orbit basics. Source: Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), Examples 4.8 and 4.9.

Node and perigee drift of a 280 × 400 km orbit at 51.43°, and the inclination of a Sun-synchronous circular orbit with a period of 100 min. The constants of the book are used.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Node drift [°/day] | -5.181 | -5.181 | +5.5e-05 | 2.0e-03 |
| Perigee drift [°/day] | 3.920 | 3.920 | +4.9e-04 | 2.0e-03 |
| Sun-synchronous altitude [km] | 758.63 | 758.63 | +2.8e-03 | 2.0e-02 |
| Sun-synchronous inclination [°] | 98.43 | 98.43 | -1.1e-03 | 1.0e-02 |
| Node drift at that inclination [10⁻⁷ rad/s] | 1.991 | 1.991 | +5.2e-05 | 1.0e-03 |

## Lambert's problem

Page: Interplanetary. Source: Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), Example 5.2.

Velocities that connect two positions around the Earth in one hour, with $\mu$ = 398,600 km³/s².

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| First velocity, x [km/s] | -5.9925 | -5.9925 | +5.4e-06 | 6.0e-05 |
| First velocity, y [km/s] | 1.9254 | 1.9254 | -3.7e-05 | 6.0e-05 |
| First velocity, z [km/s] | 3.2456 | 3.2456 | +3.7e-05 | 6.0e-05 |
| Second velocity, x [km/s] | -3.3125 | -3.3125 | +4.0e-05 | 6.0e-05 |
| Second velocity, y [km/s] | -4.1966 | -4.1966 | -1.7e-05 | 6.0e-05 |
| Second velocity, z [km/s] | -0.3853 | -0.3853 | +2.4e-06 | 6.0e-05 |

## Earth to Mars, 1996–1997

Page: Interplanetary. Source: Curtis, Orbital Mechanics for Engineering Students, 3rd ed. (2014), Example 8.8.

Launch on 7 November 1996, arrival on 12 September 1997. The book uses approximate planetary elements, Halo uses JPL's DE440 ephemeris, so differences of a few m/s are expected.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Excess speed at the Earth [km/s] | 3.1656 | 3.1625 | -3.1e-03 | 2.0e-02 |
| Excess speed at Mars [km/s] | 2.8852 | 2.8848 | -3.5e-04 | 2.0e-02 |

## Least and largest cost between moons

Page: Moon tours. Source: Campagnola and Russell, Endgame Problem Part 1, J. Guid. Control Dyn. 33(2), 463–475 (2010), Table 1.

Circular orbit at 100 km (Titan 1,500 km) to circular orbit, by many small v-infinity leveraging manoeuvres (least) or a single transfer (largest). Moon data from the paper's Table A2.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Callisto to Ganymede, least [km/s] | 1.81 | 1.81 | -4.4e-03 | 5.1e-03 |
| Callisto to Ganymede, largest [km/s] | 2.13 | 2.13 | -3.8e-03 | 5.1e-03 |
| Callisto to Europa, least [km/s] | 1.94 | 1.94 | -2.6e-03 | 5.1e-03 |
| Callisto to Europa, largest [km/s] | 3.75 | 3.75 | -3.2e-03 | 5.1e-03 |
| Callisto to Io, least [km/s] | 2.43 | 2.43 | -4.4e-03 | 5.1e-03 |
| Callisto to Io, largest [km/s] | 6.00 | 6.00 | +2.2e-03 | 5.1e-03 |
| Ganymede to Europa, least [km/s] | 1.71 | 1.71 | +3.8e-03 | 5.1e-03 |
| Ganymede to Europa, largest [km/s] | 2.18 | 2.18 | -3.1e-03 | 5.1e-03 |
| Ganymede to Io, least [km/s] | 2.30 | 2.30 | +4.1e-03 | 5.1e-03 |
| Ganymede to Io, largest [km/s] | 4.38 | 4.38 | +4.3e-03 | 5.1e-03 |
| Europa to Io, least [km/s] | 1.76 | 1.76 | -1.0e-04 | 5.1e-03 |
| Europa to Io, largest [km/s] | 2.54 | 2.54 | +4.6e-03 | 5.1e-03 |
| Titan to Rhea, least [km/s] | 1.15 | 1.15 | -3.8e-03 | 5.1e-03 |
| Titan to Rhea, largest [km/s] | 2.19 | 2.19 | +6.0e-04 | 5.1e-03 |
| Titan to Dione, least [km/s] | 1.28 | 1.28 | -3.7e-03 | 5.1e-03 |
| Titan to Dione, largest [km/s] | 3.33 | 3.33 | -4.0e-03 | 5.1e-03 |
| Titan to Tethys, least [km/s] | 1.37 | 1.37 | -1.9e-03 | 5.1e-03 |
| Titan to Tethys, largest [km/s] | 4.31 | 4.31 | -2.8e-03 | 5.1e-03 |
| Titan to Enceladus, least [km/s] | 1.43 | 1.43 | -2.5e-03 | 5.1e-03 |
| Titan to Enceladus, largest [km/s] | 5.27 | 5.27 | -1.1e-04 | 5.1e-03 |
| Rhea to Dione, least [km/s] | 0.52 | 0.52 | -1.0e-03 | 5.1e-03 |
| Rhea to Dione, largest [km/s] | 1.12 | 1.12 | -2.8e-03 | 5.1e-03 |
| Rhea to Tethys, least [km/s] | 0.66 | 0.66 | +4.4e-03 | 5.1e-03 |
| Rhea to Tethys, largest [km/s] | 2.30 | 2.30 | +2.0e-04 | 5.1e-03 |
| Rhea to Enceladus, least [km/s] | 0.78 | 0.78 | -2.6e-03 | 5.1e-03 |
| Rhea to Enceladus, largest [km/s] | 3.53 | 3.53 | -1.8e-03 | 5.1e-03 |
| Dione to Tethys, least [km/s] | 0.42 | 0.42 | +1.8e-03 | 5.1e-03 |
| Dione to Tethys, largest [km/s] | 0.97 | 0.97 | +3.0e-03 | 5.1e-03 |
| Dione to Enceladus, least [km/s] | 0.55 | 0.55 | +1.6e-03 | 5.1e-03 |
| Dione to Enceladus, largest [km/s] | 2.19 | 2.19 | +4.1e-03 | 5.1e-03 |
| Tethys to Enceladus, least [km/s] | 0.34 | 0.34 | -3.3e-04 | 5.1e-03 |
| Tethys to Enceladus, largest [km/s] | 1.00 | 1.01 | +5.2e-03 | 8.6e-03 |

## Energy kick of a distant moon flyby

Page: Moon tours. Source: Ross and Scheeres, Multiple Gravity Assists, Capture, and Escape in the Restricted Three-Body Problem, SIAM J. Appl. Dyn. Syst. 6(3), 576–596 (2007), Sec. 2 and Figs. 3.1 and 6.1.

The energy that a moon gives to an orbit outside its own in one passage, to first order in the mass ratio: the angle from the moon to the closest point at which it is largest, and its size divided by $\mu$. The $C$ of L2 is printed in the text. The other values were read from the curves of the figures, to about 0.00005 in the angle and 0.3 % in the size. The text also prints the angle for $a=1.35$, $C=3$, as 0.01. The caption of Fig. 3.1(a) gives $a=15$, and the curve agrees with that value.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| C of L2, Jupiter–Callisto, with the term μ(1 − μ) | 3.00618 | 3.00618 | -3.8e-06 | 5.0e-06 |
| a = 1.2, C = 3.0: angle of the largest kick / π | 0.00728 | 0.00728 | -1.5e-06 | 1.0e-04 |
| a = 1.2, C = 3.0: largest kick / μ | 593.0 | 592.3 | -7.3e-01 | 3.6e+00 |
| a = 1.35, C = 3.0: angle of the largest kick / π | 0.01116 | 0.01117 | +7.8e-06 | 1.0e-04 |
| a = 1.35, C = 3.0: largest kick / μ | 252.2 | 251.8 | -3.5e-01 | 1.5e+00 |
| a = 1.5, C = 3.0: angle of the largest kick / π | 0.01421 | 0.01421 | -2.8e-06 | 1.0e-04 |
| a = 1.5, C = 3.0: largest kick / μ | 156.1 | 155.8 | -3.1e-01 | 9.4e-01 |
| a = 1.3, C = 2.99: angle of the largest kick / π | 0.00631 | 0.00630 | -1.1e-05 | 1.0e-04 |
| a = 1.3, C = 2.99: largest kick / μ | 992.2 | 989.7 | -2.5e+00 | 6.0e+00 |
| a = 1.4, C = 2.99: angle of the largest kick / π | 0.00975 | 0.00972 | -3.2e-05 | 1.0e-04 |
| a = 1.4, C = 2.99: largest kick / μ | 401.1 | 401.2 | +7.3e-02 | 2.4e+00 |
| a = 15, C = 3: largest kick / μ | 23.27 | 23.28 | +1.1e-02 | 5.0e-02 |

## Endgame at Europa with three manoeuvres

Page: Moon tours. Source: Campagnola and Russell, Endgame Problem Part 1, J. Guid. Control Dyn. 33(2), 463–475 (2010), Figs. 9–11.

v-infinity reduced from 1.8 km/s on the branches 3:2 (+, 1), 4:3 (+, 0) and 6:5 (+, 0) of Fig. 9. The second one is labelled 5:4 in the paper, but the paper's sum of 6 + 4 + 3 revolutions, its 1.16 km/s after the manoeuvre and its cost belong to 4:3; on 5:4 the manoeuvre would be about 107 m/s. The paper counts whole revolutions of Europa for the flight time, 13 of them or 46.2 days; Halo adds the exact times.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Manoeuvre 1 [m/s] | 31 | 31 | -2.4e-01 | 1.0e+00 |
| Manoeuvre 2 [m/s] | 59 | 59 | -4.4e-01 | 1.0e+00 |
| Manoeuvre 3 [m/s] | 64 | 64 | +2.7e-01 | 1.0e+00 |
| Total [m/s] | 154 | 154 | -4.2e-01 | 1.5e+00 |
| Final v-infinity [km/s] | 0.77 | 0.77 | +4.4e-03 | 1.0e-02 |
| Flight time [days] | 46 | 47 | +9.9e-01 | 1.0e+00 |

## Planar orbits about L1 and the Moon

Page: Periodic orbits. Source: Broucke, Periodic Orbits in the Restricted Three-Body Problem with Earth–Moon Masses, JPL TR 32-1168 (1968), Sec. V.A and Tables 1 (family G) and 8 (family C).

The motion close to L1, and three printed orbits: start from the printed position, correct the speed, and compare the half period, the speed and the stability index k (the trace of the in-plane part of the monodromy matrix minus 2). $\mu = 0.012155099$ for L1 and $0.012155092$ for the tables, as printed.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| L1: position | 0.836892919 | 0.836892920 | +8.3e-10 | 2.0e-09 |
| L1: growth rate α | 2.93211180 | 2.93211181 | +1.3e-08 | 2.0e-08 |
| L1: frequency β | 2.33442108 | 2.33442110 | +1.6e-08 | 2.0e-08 |
| L1: period of the small ellipses | 2.69153896 | 2.69153895 | -9.7e-09 | 2.0e-08 |
| L1: ratio of the axes of the ellipses | 3.58655032 | 3.58655033 | +1.2e-08 | 2.0e-08 |
| L1 orbit, no. 17: initial speed | 0.5071492 | 0.5071492 | +5.1e-09 | 2.0e-06 |
| L1 orbit, no. 17: half period | 2.3039445 | 2.3039446 | +1.0e-07 | 2.0e-06 |
| L1 orbit, no. 17: stability index | 234.86048 | 234.86046 | -2.4e-05 | 2.0e-03 |
| L1 orbit, no. 30: initial speed | 0.6383737 | 0.6383737 | +1.1e-09 | 2.0e-06 |
| L1 orbit, no. 30: half period | 2.9191805 | 2.9191805 | +7.3e-08 | 2.0e-06 |
| L1 orbit, no. 30: stability index | 122.20746 | 122.20746 | +2.2e-06 | 2.0e-03 |
| Family C orbit, no. 116: initial speed | -2.2823609 | -2.2823609 | +2.5e-08 | 2.0e-06 |
| Family C orbit, no. 116: half period | 3.9533803 | 3.9533803 | -5.5e-08 | 2.0e-06 |
| Family C orbit, no. 116: stability index | -7.38388 | -7.38388 | -2.0e-06 | 2.0e-03 |

## Near-rectilinear halo orbits about L2

Page: Periodic orbits. Source: Zimovan-Spreen, Howell and Davis, Near rectilinear halo orbits and nearby higher-period dynamical structures, Celest. Mech. Dyn. Astron. 132:28 (2020).

Largest stability index of the near-rectilinear orbits, index at the start of the family, and closest distance to the Moon's centre of the orbits whose period is 2/9 and 1/4 of the synodic month (29.5 days), rounded in the paper. The paper does not print its units; 385,692.5 km and 377,084.15 s are assumed here, values common in the authors' other work. JPL's catalogue and the rest of Halo use 389,703 km and 382,981 s, which give 2,919 and 5,305 km for the same periods: distances in km depend on the units chosen, the stability indices do not.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Largest stability index of the near-rectilinear orbits | 1.69 | 1.69 | +2.7e-03 | 5.1e-03 |
| Stability index where the family starts | 606.11 | 606.03 | -8.4e-02 | 1.5e-01 |
| 9:2 orbit: closest distance [km] | 3,150 | 3,153 | +2.9e+00 | 3.0e+01 |
| 4:1 orbit: closest distance [km] | 5,600 | 5,621 | +2.1e+01 | 3.0e+01 |

## Bifurcations of the halo families

Page: Periodic orbits. Source: Gómez, Llibre, Martínez and Simó, Dynamics and Mission Design Near Libration Points, Vol. I, World Scientific (2001), Table 2.19.

Halo orbits at which one of the two stability parameters $\mathrm{Tr} = \lambda + 1/\lambda$ equals 2, where another family can branch off. Halo searches each family for this condition near the printed orbit and compares the initial state, the half period and the other parameter. Signs as in the book, which has the smaller primary at negative $x$. The second parameter of the first orbit is not compared.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Sun–(Earth+Moon) L1: x | -0.9998378258 | -0.9998378258 | +2.2e-13 | 1.0e-09 |
| Sun–(Earth+Moon) L1: z | -0.0030174844 | -0.0030174844 | +3.8e-13 | 1.0e-09 |
| Sun–(Earth+Moon) L1: velocity in y | 0.0422032983 | 0.0422032983 | +9.1e-12 | 2.0e-09 |
| Sun–(Earth+Moon) L1: half period | 1.143691837 | 1.143691837 | -9.2e-12 | 2.0e-08 |
| Sun–(Earth+Moon) L2: x | -1.0001744737 | -1.0001744737 | +2.4e-11 | 1.0e-09 |
| Sun–(Earth+Moon) L2: z | -0.0029977722 | -0.0029977722 | +5.2e-11 | 1.0e-09 |
| Sun–(Earth+Moon) L2: velocity in y | -0.0423026620 | -0.0423026624 | -4.4e-10 | 2.0e-09 |
| Sun–(Earth+Moon) L2: half period | 1.148305570 | 1.148305565 | -5.5e-09 | 2.0e-08 |
| Sun–(Earth+Moon) L2: second stability parameter | -1.0507776 | -1.0507778 | -2.3e-07 | 1.0e-06 |
| Earth–Moon L1: x | -0.8719559998 | -0.8719559998 | -4.9e-12 | 1.0e-09 |
| Earth–Moon L1: z | 0.1901717179 | 0.1901717179 | +1.8e-12 | 1.0e-09 |
| Earth–Moon L1: velocity in y | -0.2372718053 | -0.2372718053 | +9.7e-12 | 2.0e-09 |
| Earth–Moon L1: half period | 1.115040129 | 1.115040129 | -3.6e-11 | 2.0e-08 |
| Earth–Moon L1: second stability parameter | -0.7544271 | -0.7544271 | -1.4e-09 | 1.0e-06 |
| Earth–Moon L2: x | -0.9127882600 | -0.9127882600 | +1.0e-11 | 1.0e-09 |
| Earth–Moon L2: z | 0.2071642595 | 0.2071642595 | -6.5e-12 | 1.0e-09 |
| Earth–Moon L2: velocity in y | -0.1544176720 | -0.1544176720 | -2.4e-11 | 2.0e-09 |
| Earth–Moon L2: half period | 0.915862518 | 0.915862518 | +3.0e-11 | 2.0e-08 |
| Earth–Moon L2: second stability parameter | -4.6589538 | -4.6589538 | +4.1e-10 | 1.0e-06 |

## Orbits near the 3:1 resonance with the Moon

Page: Periodic orbits. Source: Dichmann, Lebois and Carrico, Dynamics of orbits near 3:1 resonance in the Earth–Moon system, J. Astronaut. Sci. 60, 51–86 (2013), Table 1.

Three periodic orbits studied for the extended mission of IBEX: one in the plane of the Moon's orbit, one symmetric about the $xz$ plane and one symmetric about the $x$ axis. Halo starts from the printed $x$, corrects the other components, and compares the state, the period, the Jacobi constant and the Floquet multipliers, for $\mu = 0.0121505$ as printed. Multiplier 6 is the reciprocal or the conjugate of multiplier 5. The tolerance of the states allows for the convergence of the printed orbits, which is not stated.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Planar: velocity in y | 0.25043310 | 0.25043322 | +1.2e-07 | 5.0e-07 |
| Planar: period | 6.27459754 | 6.27459757 | +2.8e-08 | 5.0e-07 |
| Planar: Jacobi constant | 3.04158388 | 3.04158377 | -1.1e-07 | 5.0e-07 |
| Planar: multiplier 3, real part | 0.7172 | 0.7172 | +2.4e-05 | 1.0e-04 |
| Planar: multiplier 5, real part | 0.9922 | 0.9922 | -3.6e-05 | 1.0e-04 |
| Reflection: z | 0.31004867 | 0.31004857 | -1.0e-07 | 5.0e-07 |
| Reflection: velocity in y | 0.06950217 | 0.06950217 | +2.4e-09 | 5.0e-07 |
| Reflection: period | 6.26105536 | 6.26105541 | +5.1e-08 | 5.0e-07 |
| Reflection: Jacobi constant | 3.05024235 | 3.05024243 | +8.1e-08 | 5.0e-07 |
| Reflection: multiplier 3, real part | 0.8097 | 0.8097 | +1.7e-05 | 1.0e-04 |
| Reflection: multiplier 5, real part | 0.9997 | 0.9997 | +4.3e-05 | 1.0e-04 |
| Axial: velocity in y | 0.33447503 | 0.33447504 | +6.2e-09 | 5.0e-07 |
| Axial: velocity in z | -0.21472796 | -0.21472768 | +2.8e-07 | 5.0e-07 |
| Axial: period | 6.27964378 | 6.27964379 | +1.4e-08 | 5.0e-07 |
| Axial: Jacobi constant | 2.93303141 | 2.93303147 | +6.4e-08 | 5.0e-07 |
| Axial: multiplier 3, real part | 0.7194 | 0.7194 | -2.5e-05 | 1.0e-04 |
| Axial: multiplier 5, real part | 0.9907 | 0.9907 | +1.8e-05 | 1.0e-04 |

## Halo families of the Sun–Earth problem

Page: Periodic orbits. Source: Gómez, Llibre, Martínez and Simó, Dynamics and Mission Design Near Libration Points, Vol. I, World Scientific (2001), Tables 2.13 and 2.14.

The orbits that the book plots. Halo starts from the printed $x$, corrects the other components, and compares the state, the half period and the two stability parameters $P$ and $Q$, each $\lambda + 1/\lambda$ of one pair of multipliers. Signs as in the book, which has the smaller primary at negative $x$. $\mu = 0.3040357143 \cdot 10^{-5}$.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| L1, orbit 4: z | -0.0049016082 | -0.0049016082 | -9.6e-14 | 1.0e-08 |
| L1, orbit 4: velocity in y | 0.0211001081 | 0.0211001081 | +9.6e-13 | 1.0e-08 |
| L1, orbit 4: half period | 1.485346399 | 1.485346399 | -1.3e-11 | 1.0e-08 |
| L1, orbit 4: stability parameter P | 287.327767 | 287.327767 | -6.1e-08 | 1.0e-05 |
| L1, orbit 4: stability parameter Q | -0.021246 | -0.021246 | -3.1e-10 | 1.0e-05 |
| L1, orbit 9: z | -0.0045937723 | -0.0045937723 | -2.8e-13 | 1.0e-08 |
| L1, orbit 9: velocity in y | 0.0310048537 | 0.0310048537 | -2.2e-12 | 1.0e-08 |
| L1, orbit 9: half period | 1.352715260 | 1.352715260 | +4.3e-11 | 1.0e-08 |
| L1, orbit 9: stability parameter P | 35.535867 | 35.535867 | +1.7e-08 | 1.0e-05 |
| L1, orbit 9: stability parameter Q | -2.000151 | -2.000151 | +1.0e-11 | 1.0e-05 |
| L1, orbit 13: z | -0.0024106841 | -0.0024106841 | -2.5e-11 | 1.0e-08 |
| L1, orbit 13: velocity in y | 0.0478413631 | 0.0478413628 | -3.0e-10 | 1.0e-08 |
| L1, orbit 13: half period | 1.063029916 | 1.063029916 | +9.0e-10 | 1.0e-08 |
| L1, orbit 13: stability parameter P | 0.466768 | 0.466765 | -2.6e-06 | 1.0e-05 |
| L1, orbit 13: stability parameter Q | -2.029765 | -2.029765 | -8.2e-08 | 1.0e-05 |
| L2, orbit 4: z | -0.0046431090 | -0.0046431090 | -1.4e-12 | 1.0e-08 |
| L2, orbit 4: velocity in y | -0.0193059074 | -0.0193059074 | -8.6e-12 | 1.0e-08 |
| L2, orbit 4: half period | 1.513302066 | 1.513302066 | -6.2e-11 | 1.0e-08 |
| L2, orbit 4: stability parameter P | 406.000866 | 406.000866 | -5.9e-07 | 1.0e-05 |
| L2, orbit 4: stability parameter Q | 0.562055 | 0.562055 | -2.7e-09 | 1.0e-05 |
| L2, orbit 7: z | -0.0045380625 | -0.0045380625 | +3.4e-12 | 1.0e-08 |
| L2, orbit 7: velocity in y | -0.0312210556 | -0.0312210556 | -2.7e-11 | 1.0e-08 |
| L2, orbit 7: half period | 1.358046930 | 1.358046930 | -5.0e-10 | 1.0e-08 |
| L2, orbit 7: stability parameter P | 34.735092 | 34.735092 | -2.0e-07 | 1.0e-05 |
| L2, orbit 7: stability parameter Q | -1.999524 | -1.999524 | -1.9e-10 | 1.0e-05 |
| L2, orbit 11: z | -0.0024895544 | -0.0024895544 | -9.3e-12 | 1.0e-08 |
| L2, orbit 11: velocity in y | -0.0469651398 | -0.0469651397 | +9.8e-11 | 1.0e-08 |
| L2, orbit 11: half period | 1.078963343 | 1.078963344 | +1.1e-09 | 1.0e-08 |
| L2, orbit 11: stability parameter P | 0.385217 | 0.385216 | -1.4e-07 | 1.0e-05 |
| L2, orbit 11: stability parameter Q | -1.732602 | -1.732602 | +3.4e-08 | 1.0e-05 |

## Halo families of the Earth–Moon problem

Page: Periodic orbits. Source: Gómez, Llibre, Martínez and Simó, Dynamics and Mission Design Near Libration Points, Vol. I, World Scientific (2001), Tables 2.15, 2.16 and 2.17.

The orbits that the book plots. Halo starts from the printed $x$, corrects the other components, and compares the state, the half period and the two stability parameters $P$ and $Q$, each $\lambda + 1/\lambda$ of one pair of multipliers. Signs as in the book, which has the smaller primary at negative $x$. $\mu = 0.012150668$. The parameter $Q$ of orbit 17 about L2 is not compared.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| L1, orbit 5: z | 0.1104413860 | 0.1104413860 | +2.8e-12 | 1.0e-08 |
| L1, orbit 5: velocity in y | -0.2259270982 | -0.2259270982 | -2.1e-12 | 1.0e-08 |
| L1, orbit 5: half period | 1.393767224 | 1.393767224 | +9.3e-13 | 1.0e-08 |
| L1, orbit 5: stability parameter P | 436.658437 | 436.658437 | -3.1e-08 | 1.0e-05 |
| L1, orbit 5: stability parameter Q | 0.247977 | 0.247977 | -1.1e-10 | 1.0e-05 |
| L1, orbit 9: z | 0.1643796825 | 0.1643796825 | +1.0e-12 | 1.0e-08 |
| L1, orbit 9: velocity in y | -0.2635881350 | -0.2635881350 | -1.2e-13 | 1.0e-08 |
| L1, orbit 9: half period | 1.332696684 | 1.332696684 | -2.2e-12 | 1.0e-08 |
| L1, orbit 9: stability parameter P | 49.312275 | 49.312275 | -1.3e-09 | 1.0e-05 |
| L1, orbit 9: stability parameter Q | -2.000244 | -2.000244 | -4.1e-12 | 1.0e-05 |
| L1, orbit 13: z | 0.1899609619 | 0.1899609619 | +4.1e-13 | 1.0e-08 |
| L1, orbit 13: velocity in y | -0.2380605106 | -0.2380605106 | +2.1e-13 | 1.0e-08 |
| L1, orbit 13: half period | 1.118393090 | 1.118393090 | +2.8e-12 | 1.0e-08 |
| L1, orbit 13: stability parameter P | 2.126212 | 2.126212 | +2.0e-10 | 1.0e-05 |
| L1, orbit 13: stability parameter Q | -0.726145 | -0.726145 | -1.1e-10 | 1.0e-05 |
| L1, orbit 35: z | 0.0000266927 | 0.0000266859 | -6.8e-09 | 1.0e-08 |
| L1, orbit 35: velocity in y | -2.0284738275 | -2.0284738275 | +3.5e-12 | 1.0e-08 |
| L1, orbit 35: half period | 1.414681195 | 1.414681195 | +1.3e-12 | 1.0e-08 |
| L1, orbit 35: stability parameter P | 2.000000 | 2.000000 | +8.5e-11 | 1.0e-05 |
| L1, orbit 35: stability parameter Q | -4.770044 | -4.770044 | +2.5e-10 | 1.0e-05 |
| L2, orbit 4: z | 0.1483795698 | 0.1483795698 | -2.6e-12 | 1.0e-08 |
| L2, orbit 4: velocity in y | 0.2188597727 | 0.2188597727 | -4.7e-12 | 1.0e-08 |
| L2, orbit 4: half period | 1.592742890 | 1.592742890 | -1.2e-12 | 1.0e-08 |
| L2, orbit 4: stability parameter P | 203.972502 | 203.972502 | +4.6e-08 | 1.0e-05 |
| L2, orbit 4: stability parameter Q | -0.038519 | -0.038519 | +2.5e-10 | 1.0e-05 |
| L2, orbit 8: z | 0.1946598840 | 0.1946598840 | -2.0e-12 | 1.0e-08 |
| L2, orbit 8: velocity in y | 0.2210982763 | 0.2210982763 | +2.0e-12 | 1.0e-08 |
| L2, orbit 8: half period | 1.381298061 | 1.381298061 | +3.0e-11 | 1.0e-08 |
| L2, orbit 8: stability parameter P | 22.622373 | 22.622373 | +6.3e-09 | 1.0e-05 |
| L2, orbit 8: stability parameter Q | -2.000058 | -2.000058 | -6.2e-12 | 1.0e-05 |
| L2, orbit 13: z | 0.2013010698 | 0.2013010698 | +4.2e-13 | 1.0e-08 |
| L2, orbit 13: velocity in y | 0.1838837908 | 0.1838837908 | +1.6e-12 | 1.0e-08 |
| L2, orbit 13: half period | 1.081833465 | 1.081833465 | +1.5e-11 | 1.0e-08 |
| L2, orbit 13: stability parameter P | -0.168760 | -0.168760 | +4.1e-10 | 1.0e-05 |
| L2, orbit 13: stability parameter Q | -2.044128 | -2.044128 | -7.0e-11 | 1.0e-05 |
| L2, orbit 17: z | 0.1329058968 | 0.1329058968 | +2.9e-12 | 1.0e-08 |
| L2, orbit 17: velocity in y | 0.0234786807 | 0.0234786807 | +1.6e-12 | 1.0e-08 |
| L2, orbit 17: half period | 0.462158993 | 0.462158993 | +1.3e-11 | 1.0e-08 |
| L2, orbit 17: stability parameter P | 1.711831 | 1.711834 | +2.6e-06 | 1.0e-05 |
| L3, orbit 4: z | 1.1356755643 | 1.1356755643 | -3.7e-12 | 1.0e-08 |
| L3, orbit 4: velocity in y | -1.0334220039 | -1.0334220040 | -8.7e-13 | 1.0e-08 |
| L3, orbit 4: half period | 3.116039031 | 3.116039031 | +5.5e-12 | 1.0e-08 |
| L3, orbit 4: stability parameter P | 2.549769 | 2.549769 | +2.5e-10 | 1.0e-05 |
| L3, orbit 4: stability parameter Q | 1.998459 | 1.998459 | +9.5e-12 | 1.0e-05 |
| L3, orbit 8: z | 1.9175921541 | 1.9175921540 | -3.3e-12 | 1.0e-08 |
| L3, orbit 8: velocity in y | -0.1301746374 | -0.1301746374 | +3.8e-13 | 1.0e-08 |
| L3, orbit 8: half period | 2.985526956 | 2.985526956 | +5.5e-12 | 1.0e-08 |
| L3, orbit 8: stability parameter P | 1.998061 | 1.998066 | +4.6e-06 | 1.0e-05 |
| L3, orbit 8: stability parameter Q | 1.892498 | 1.892496 | -2.1e-06 | 1.0e-05 |

## Collinear equilibrium points

Page: Periodic orbits. Source: Barrabés and Mikkola, Families of periodic horseshoe orbits in the restricted three-body problem, Astron. Astrophys. 432, 1115–1129 (2005), Table 1.

Position and Jacobi constant of the three collinear points for two mass parameters. The paper has the smaller primary at negative $x$, its $L_1$ and $L_2$ are Halo's $L_2$ and $L_1$, and its Jacobi constant includes the term $\mu(1-\mu)$. Names and values are given as in the paper.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| μ = 10⁻⁴, L1: x | -1.0324251917 | -1.0324251917 | +1.0e-11 | 2.0e-10 |
| μ = 10⁻⁴, L1: Jacobi constant | 3.008955890917 | 3.008955890917 | -2.5e-13 | 2.0e-12 |
| μ = 10⁻⁴, L2: x | -0.9680652061 | -0.9680652061 | -4.8e-11 | 2.0e-10 |
| μ = 10⁻⁴, L2: Jacobi constant | 3.009089235145 | 3.009089235145 | -1.5e-13 | 2.0e-12 |
| μ = 10⁻⁴, L3: x | 1.0000416667 | 1.0000416667 | -3.3e-11 | 2.0e-10 |
| μ = 10⁻⁴, L3: Jacobi constant | 3.000199989791 | 3.000199989791 | +4.7e-13 | 2.0e-12 |
| Sun–(Earth+Moon), L1: x | -1.0100749392 | -1.0100749392 | +5.6e-13 | 2.0e-10 |
| Sun–(Earth+Moon), L1: Jacobi constant | 3.000896881934 | 3.000896881934 | -1.2e-13 | 2.0e-12 |
| Sun–(Earth+Moon), L2: x | -0.9899862401 | -0.9899862402 | -8.4e-11 | 2.0e-10 |
| Sun–(Earth+Moon), L2: Jacobi constant | 3.000900935559 | 3.000900935559 | +1.0e-13 | 2.0e-12 |
| Sun–(Earth+Moon), L3: x | 1.0000012667 | 1.0000012667 | +1.3e-14 | 2.0e-10 |
| Sun–(Earth+Moon), L3: Jacobi constant | 3.000006080366 | 3.000006080366 | +4.0e-13 | 2.0e-12 |

## Horseshoe orbits

Page: Periodic orbits. Source: Barrabés and Mikkola, Families of periodic horseshoe orbits in the restricted three-body problem, Astron. Astrophys. 432, 1115–1129 (2005), Table 2.

The orbit of least eccentricity of each of the families A, B and C, for $\mu = 10^{-4}$. The orbits last up to 66 revolutions of the primaries. Halo starts from the printed $x$, corrects the velocity, and compares it with the period, the Jacobi constant and the planar stability parameter $\lambda + 1/\lambda$. The Jacobi constant of the paper includes the term $\mu(1-\mu)$.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| A(6): velocity in y | -0.02387969853 | -0.02387969853 | -4.0e-13 | 2.0e-11 |
| A(6): period, in revolutions of the primaries | 66.09063002 | 66.09063003 | +7.2e-09 | 2.0e-08 |
| A(6): Jacobi constant | 3.000384180205 | 3.000384180205 | -3.3e-14 | 2.0e-12 |
| A(6): planar stability parameter | 1.9946518 | 1.9946518 | +8.1e-10 | 1.0e-06 |
| B(5): velocity in y | -0.05281431146 | -0.05281431146 | +9.0e-13 | 2.0e-11 |
| B(5): period, in revolutions of the primaries | 35.76145941 | 35.76145940 | -5.2e-09 | 2.0e-08 |
| B(5): Jacobi constant | 3.001100061306 | 3.001100061306 | +1.3e-13 | 2.0e-12 |
| B(5): planar stability parameter | -0.1160815 | -0.1160815 | -6.9e-08 | 1.0e-06 |
| C(4): velocity in y | -0.07736088966 | -0.07736088966 | -8.4e-13 | 2.0e-11 |
| C(4): period, in revolutions of the primaries | 17.54131489 | 17.54131489 | +4.1e-10 | 2.0e-08 |
| C(4): Jacobi constant | 3.002112554758 | 3.002112554758 | -3.4e-13 | 2.0e-12 |
| C(4): planar stability parameter | 2,150.3965 | 2,150.3965 | +4.2e-05 | 2.0e-04 |

## Retrograde co-orbital orbits of the Earth–Moon problem

Page: Periodic orbits. Source: Oshima, 3D stable and weakly unstable periodic orbits around the Earth near the retrograde co-orbital resonance with the Moon, Astrophys. Space Sci. 367, 42 (2022), Table 3.

All fifteen orbits of the table: five in the plane of the Moon's orbit, five symmetric about the $x$ axis and five about the $xz$ plane, up to nearly polar ones. Halo holds the printed $x$ of a planar orbit, or the printed $z$ or $\dot z$ of a spatial one, corrects the other components, and compares them with the period. $\mu = 0.0121506683$, from Topputo (2013), to which the paper refers for its constants.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Orbit 1: velocity in y | -1.94490125 | -1.94490125 | +2.7e-09 | 1.0e-08 |
| Orbit 1: period | 2.75149510 | 2.75149509 | -5.2e-09 | 1.0e-08 |
| Orbit 2: velocity in y | 1.97270464 | 1.97270464 | -6.8e-10 | 1.0e-08 |
| Orbit 2: period | 6.26067341 | 6.26067341 | -4.5e-09 | 1.0e-08 |
| Orbit 3: velocity in y | -2.59118566 | -2.59118566 | +9.9e-10 | 1.0e-08 |
| Orbit 3: period | 6.34524340 | 6.34524340 | -6.9e-11 | 1.0e-08 |
| Orbit 4: velocity in y | 2.04255911 | 2.04255911 | -4.0e-09 | 1.0e-08 |
| Orbit 4: period | 6.24997582 | 6.24997582 | -8.5e-10 | 1.0e-08 |
| Orbit 5: velocity in y | 2.10807126 | 2.10807126 | -4.4e-09 | 1.0e-08 |
| Orbit 5: period | 3.51465476 | 3.51465476 | -4.8e-09 | 1.0e-08 |
| Orbit 6: x | 0.92131727 | 0.92131727 | -4.5e-10 | 1.0e-08 |
| Orbit 6: velocity in y | -2.03329970 | -2.03329970 | +4.7e-09 | 1.0e-08 |
| Orbit 6: period | 6.29988560 | 6.29988560 | -2.9e-09 | 1.0e-08 |
| Orbit 7: x | -1.15754856 | -1.15754856 | -3.9e-09 | 1.0e-08 |
| Orbit 7: velocity in y | 1.97093249 | 1.97093249 | +2.1e-10 | 1.0e-08 |
| Orbit 7: period | 6.39841842 | 6.39841842 | -7.7e-10 | 1.0e-08 |
| Orbit 8: x | 0.88082229 | 0.88082228 | -2.5e-10 | 1.0e-08 |
| Orbit 8: velocity in y | -2.06341968 | -2.06341968 | +7.2e-10 | 1.0e-08 |
| Orbit 8: period | 6.77545909 | 6.77545909 | -2.0e-09 | 1.0e-08 |
| Orbit 9: x | -1.12738404 | -1.12738404 | -2.6e-09 | 1.0e-08 |
| Orbit 9: velocity in y | 2.06657997 | 2.06657997 | -4.8e-09 | 1.0e-08 |
| Orbit 9: period | 6.84238502 | 6.84238502 | -5.1e-10 | 1.0e-08 |
| Orbit 10: x | -1.01262286 | -1.01262286 | -5.7e-10 | 1.0e-08 |
| Orbit 10: velocity in y | 1.86969545 | 1.86969545 | -4.3e-09 | 1.0e-08 |
| Orbit 10: period | 6.33176043 | 6.33176043 | +3.6e-09 | 1.0e-08 |
| Orbit 11: x | -1.00027085 | -1.00027085 | -3.5e-10 | 1.0e-08 |
| Orbit 11: velocity in y | 1.07364225 | 1.07364225 | -2.0e-09 | 1.0e-08 |
| Orbit 11: period | 6.25629646 | 6.25629646 | +2.3e-10 | 1.0e-08 |
| Orbit 12: x | -1.67549069 | -1.67549069 | -2.3e-09 | 1.0e-08 |
| Orbit 12: velocity in y | 1.72704292 | 1.72704292 | -4.9e-09 | 1.0e-08 |
| Orbit 12: period | 6.26454251 | 6.26454251 | -4.1e-09 | 1.0e-08 |
| Orbit 13: x | -0.98068116 | -0.98068116 | +2.7e-10 | 1.0e-08 |
| Orbit 13: velocity in y | 2.01793883 | 2.01793883 | -3.6e-09 | 1.0e-08 |
| Orbit 13: period | 6.29732696 | 6.29732696 | -5.0e-09 | 1.0e-08 |
| Orbit 14: x | -1.19786182 | -1.19786182 | -1.8e-09 | 1.0e-08 |
| Orbit 14: velocity in y | 1.76762026 | 1.76762026 | +1.1e-09 | 1.0e-08 |
| Orbit 14: period | 6.37370218 | 6.37370218 | +4.4e-09 | 1.0e-08 |
| Orbit 15: x | -0.01730563 | -0.01730563 | -1.2e-10 | 1.0e-08 |
| Orbit 15: velocity in y | 2.83649588 | 2.83649588 | +2.9e-09 | 1.0e-08 |
| Orbit 15: period | 6.33644612 | 6.33644612 | -3.3e-09 | 1.0e-08 |

## Resonant orbits of the Jupiter–Europa problem

Page: Poincaré map. Source: Kumar, Anderson and de la Llave, High-order resonant orbit manifold expansions for mission design in the planar circular restricted 3-body problem, arXiv:2109.14800 (2021), Table 1.

Unstable orbits in exterior resonance with Europa at $C = 3.0024$. Halo starts from the printed $x$, corrects the velocity, and compares it with the period, the Jacobi constant and the unstable eigenvalue of the monodromy matrix. $\mu = 2.5266448850435028 \cdot 10^{-5}$, as in the paper.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| 3:4: velocity in y | 0.609863420587 | 0.609863420587 | +0.0e+00 | 1.0e-11 |
| 3:4: period | 25.338526603 | 25.338526603 | +0.0e+00 | 1.0e-08 |
| 3:4: Jacobi constant | 3.00240000000 | 3.00240000000 | -1.2e-12 | 1.0e-11 |
| 3:4: unstable eigenvalue | 88.17509 | 88.17509 | +7.0e-08 | 2.0e-04 |
| 5:6: velocity in y | 0.371411618065 | 0.371411618064 | -4.9e-15 | 1.0e-11 |
| 5:6: period | 38.328135172 | 38.328135168 | -3.7e-09 | 1.0e-08 |
| 5:6: Jacobi constant | 3.00240000000 | 3.00240000000 | +4.4e-15 | 1.0e-11 |
| 5:6: unstable eigenvalue | 795.88358 | 795.88366 | +8.8e-05 | 2.0e-04 |

## Periodic orbits of Hill's problem

Page: Your own trajectory. Source: Aydin and Batkhin, Studying network of symmetric periodic orbit families of the Hill problem via symplectic invariants, Celest. Mech. Dyn. Astron. 137, 12 (2025), Table 3.

The members of the prograde family $g$ and of the retrograde family $f$ for which the table gives a rational rotation angle. Halo starts from the printed $x$, corrects the velocity, and compares it with the period, the Jacobi constant $\Gamma = 3x^2 + 2/r - v^2$ and the cosine of the rotation angle, $(\lambda + 1/\lambda)/2$ for the planar or the spatial pair of multipliers. Three periods and one angle of the table are not compared.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| g, x = 0.2748: velocity in y | 1.700934 | 1.700935 | +7.3e-07 | 5.0e-06 |
| g, x = 0.2748: period | 1.14495 | 1.14496 | +7.3e-06 | 1.1e-05 |
| g, x = 0.2748: Jacobi constant | 4.61077 | 4.61076 | -2.2e-06 | 2.0e-05 |
| g, x = 0.2748: cosine of the spatial rotation angle | 0.30902 | 0.30902 | +2.4e-06 | 1.0e-05 |
| g, x = 0.3012: velocity in y | 1.623019 | 1.623019 | -1.2e-08 | 5.0e-06 |
| g, x = 0.3012: period | 1.41824 | 1.41824 | +2.7e-06 | 1.1e-05 |
| g, x = 0.3012: Jacobi constant | 4.27892 | 4.27892 | -5.4e-08 | 2.0e-05 |
| g, x = 0.3012: cosine of the spatial rotation angle | 0.00000 | -0.00000 | -6.2e-08 | 1.0e-05 |
| g, x = 0.3276: velocity in y | 1.596748 | 1.596748 | +2.1e-09 | 5.0e-06 |
| g, x = 0.3276: period | 1.88441 | 1.88442 | +8.9e-06 | 1.1e-05 |
| g, x = 0.3276: Jacobi constant | 3.87662 | 3.87662 | +2.3e-08 | 2.0e-05 |
| g, x = 0.3276: cosine of the spatial rotation angle | -0.50000 | -0.50000 | +2.6e-08 | 1.0e-05 |
| g, x = 0.3108: velocity in y | 1.914813 | 1.914813 | -4.0e-08 | 5.0e-06 |
| g, x = 0.3108: Jacobi constant | 3.05747 | 3.05747 | +7.5e-08 | 2.0e-05 |
| g, x = 0.3108: cosine of the spatial rotation angle | -1.00000 | -1.00000 | +1.4e-10 | 1.0e-05 |
| f, x = 0.3347: velocity in y | -2.110195 | -2.110198 | -2.5e-06 | 5.0e-06 |
| f, x = 0.3347: period | 1.05798 | 1.05798 | +4.7e-06 | 1.1e-05 |
| f, x = 0.3347: Jacobi constant | 1.85815 | 1.85814 | -9.8e-06 | 2.0e-05 |
| f, x = 0.3347: cosine of the spatial rotation angle | 0.62349 | 0.62349 | +1.6e-07 | 1.0e-05 |
| f, x = 0.3895: velocity in y | -2.056749 | -2.056749 | -2.2e-07 | 5.0e-06 |
| f, x = 0.3895: period | 1.29459 | 1.29460 | +7.5e-06 | 1.1e-05 |
| f, x = 0.3895: Jacobi constant | 1.35929 | 1.35929 | +6.0e-09 | 2.0e-05 |
| f, x = 0.3895: cosine of the spatial rotation angle | 0.50000 | 0.50000 | -2.8e-07 | 1.0e-05 |
| f, x = 0.4812: velocity in y | -2.023782 | -2.023782 | -2.0e-07 | 5.0e-06 |
| f, x = 0.4812: period | 1.70487 | 1.70487 | +3.5e-06 | 1.1e-05 |
| f, x = 0.4812: Jacobi constant | 0.75514 | 0.75514 | +1.1e-08 | 2.0e-05 |
| f, x = 0.4812: cosine of the spatial rotation angle | 0.30902 | 0.30902 | +3.5e-09 | 1.0e-05 |
| f, x = 0.6551: velocity in y | -2.079680 | -2.079680 | +7.5e-09 | 5.0e-06 |
| f, x = 0.6551: Jacobi constant | 0.01539 | 0.01539 | +5.7e-07 | 2.0e-05 |
| f, x = 0.6551: cosine of the planar rotation angle | -0.50000 | -0.50000 | +1.7e-07 | 1.0e-05 |
| f, x = 1.0235: velocity in y | -2.464016 | -2.464017 | -8.6e-07 | 5.0e-06 |
| f, x = 1.0235: period | 4.04268 | 4.04268 | +3.1e-06 | 1.1e-05 |
| f, x = 1.0235: Jacobi constant | -0.97456 | -0.97456 | -3.5e-08 | 2.0e-05 |
| f, x = 1.1871: velocity in y | -2.700192 | -2.700192 | -9.5e-08 | 5.0e-06 |
| f, x = 1.1871: period | 4.56284 | 4.56284 | +3.0e-06 | 1.1e-05 |
| f, x = 1.1871: Jacobi constant | -1.37890 | -1.37890 | -5.2e-08 | 2.0e-05 |
| f, x = 1.1871: cosine of the spatial rotation angle | 0.50000 | 0.50000 | -3.0e-09 | 1.0e-05 |
| f, x = 1.1999: velocity in y | -2.719849 | -2.719850 | -5.2e-07 | 5.0e-06 |
| f, x = 1.1999: Jacobi constant | -1.41162 | -1.41162 | +1.3e-07 | 2.0e-05 |
| f, x = 1.1999: cosine of the planar rotation angle | -0.50000 | -0.50000 | +1.5e-08 | 1.0e-05 |

## Orbits of the JPL catalogue

Page: Periodic orbits. Source: JPL Three-Body Periodic Orbit Catalog, ssd.jpl.nasa.gov/tools/periodic_orbits.html (values read in 2026).

Correct a rounded copy of the catalogue's initial state (three decimals) and compare period and Jacobi constant.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| L1 halo: period | 3.01075363 | 3.01075363 | +8.9e-14 | 1.0e-07 |
| L1 halo: Jacobi constant | 2.29454940 | 2.29454940 | -2.9e-13 | 1.0e-07 |
| L1 Lyapunov: period | 5.57821563 | 5.57821563 | +3.9e-13 | 1.0e-07 |
| L1 Lyapunov: Jacobi constant | 2.95071844 | 2.95071844 | -1.4e-13 | 1.0e-07 |
| Distant retrograde: period | 6.22130140 | 6.22130140 | -1.7e-13 | 1.0e-07 |
| Distant retrograde: Jacobi constant | 2.43729860 | 2.43729860 | -3.6e-15 | 1.0e-07 |

## Heteroclinic connection, Sun–Jupiter

Page: Manifolds & connections. Source: Koon, Lo, Marsden and Ross, Heteroclinic connections between periodic orbits and resonance transitions in celestial mechanics, Chaos 10(2), 427–469 (2000), Fig. 22(b).

Planar connection from an L1 to an L2 Lyapunov orbit at $C = 3.037$, which is smaller by $\mu(1-\mu)$ in Halo. The points on the section $x = 1-\mu$ were read from the figure, to about ±0.0004 in $y$ and ±0.008 in $\dot y$.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Connection 1: y | 0.0412 | 0.0411 | -2.9e-05 | 4.0e-04 |
| Connection 1: ẏ | -0.062 | -0.061 | +1.2e-03 | 8.0e-03 |
| Connection 2: y | 0.0422 | 0.0422 | +2.7e-05 | 4.0e-04 |
| Connection 2: ẏ | -0.013 | -0.013 | -2.5e-04 | 8.0e-03 |

## From low Earth orbit to halo orbits near the Moon

Page: Reaching an orbit. Source: Parker and Anderson, Low-Energy Lunar Trajectory Design, JPL Deep Space Communications and Navigation Series (2013), Tables 3-3, 3-4 and 3-11.

Two manoeuvres parallel to the velocity: the departure from a circular orbit at 185 km, and the insertion into the stable manifold of a northern L1 or southern L2 halo orbit. The book names an orbit by $x_0$, a point on it by $\tau$ and gives the time on the manifold; Halo selects the transfer with the smallest Δv within 0.012 of $\tau$ and a quarter of a day of that time. The book's values for the Earth and for $\mu$ are used.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| L1, x₀ = 320,569 km: both manoeuvres [m/s] | 3,670.3 | 3,670.5 | +1.8e-01 | 1.0e+00 |
| L1, x₀ = 320,569 km: inclination [°] | 30.0 | 30.1 | +7.2e-02 | 1.0e+00 |
| L1, x₀ = 335,440 km: both manoeuvres [m/s] | 3,624.5 | 3,624.3 | -1.6e-01 | 1.0e+00 |
| L1, x₀ = 335,440 km: inclination [°] | 47.7 | 48.6 | +8.7e-01 | 1.0e+00 |
| L1, x₀ = 350,325 km: both manoeuvres [m/s] | 4,073.9 | 4,074.3 | +3.9e-01 | 1.0e+00 |
| L1, x₀ = 350,325 km: inclination [°] | 8.6 | 8.8 | +1.6e-01 | 1.0e+00 |
| L1, x₀ = 317,035 km: both manoeuvres [m/s] | 3,643.0 | 3,642.8 | -1.7e-01 | 1.0e+00 |
| L1, x₀ = 317,035 km: inclination [°] | 5.0 | 5.0 | +1.7e-03 | 1.0e+00 |
| L1, x₀ = 318,745 km: both manoeuvres [m/s] | 3,623.4 | 3,623.2 | -1.6e-01 | 1.0e+00 |
| L1, x₀ = 318,745 km: inclination [°] | 7.5 | 7.5 | -9.9e-03 | 1.0e+00 |
| L2, x₀ = 382,074 km: both manoeuvres [m/s] | 3,947.7 | 3,947.6 | -7.5e-02 | 1.0e+00 |
| L2, x₀ = 382,074 km: inclination [°] | 19.0 | 19.0 | +4.0e-02 | 1.0e+00 |
| L2, x₀ = 412,311 km: both manoeuvres [m/s] | 4,032.8 | 4,032.7 | -1.4e-01 | 1.0e+00 |
| L2, x₀ = 412,311 km: inclination [°] | 12.1 | 12.2 | +5.3e-02 | 1.0e+00 |
| L2, x₀ = 430,202 km: both manoeuvres [m/s] | 4,109.9 | 4,109.8 | -7.0e-02 | 1.0e+00 |
| L2, x₀ = 430,202 km: inclination [°] | 2.0 | 2.1 | +6.2e-02 | 1.0e+00 |

## Transfer to the Gateway orbit with a manoeuvre at the Moon

Page: Reaching an orbit. Source: Ueda, Temporal Deep Unrolling-Based Global Search for Earth-Moon L2 NRHO Transfer Trajectories and Identification of New Solution Families, IAC-26-C1.7.1 (2026), Table 6, transfer 7.

From a circular orbit at 200 km, inclined 30°, to the near-rectilinear halo orbit with a period of 6.5624 days, with manoeuvres at the closest approach to the Moon and on arrival. The orbit is computed again from the printed distance below the Moon. Halo minimises the sum for a time of flight of at most 6.049 days; the cost function of the paper also contains the time of flight, so that the two results need not be equal.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Period of the orbit [days] | 6.5624 | 6.5624 | -4.6e-05 | 1.0e-04 |
| Speed at the apolune [km/s] | 0.105411 | 0.105411 | -6.6e-08 | 2.0e-06 |
| Departure manoeuvre [m/s] | 3,131.7 | 3,131.7 | -9.0e-03 | 2.0e+00 |
| The two later manoeuvres [m/s] | 390.19 | 390.14 | -5.0e-02 | 3.0e+00 |
| Flight time [days] | 6.0492 | 6.0078 | -4.1e-02 | 3.0e-01 |

## Minimum distance of the manifold of a Sun–Earth halo orbit from the Earth

Page: Reaching an orbit. Source: Gómez, Llibre, Martínez and Simó, Dynamics and Mission Design Near Libration Points, Vol. I, World Scientific (2001), section 3.4.2.

Minimum distance of the stable manifold of an L1 halo orbit from the centre of the Earth, with the speed and the inclination at this point. The amplitude $\beta$ is the first harmonic of $z$ divided by the distance from L1 to the Earth. The mass of the Moon is added to that of the Earth; the last speed is computed without it.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| β = 0.08: smallest distance [km] | 11,327.0 | 11,326.9 | -6.1e-02 | 2.0e+00 |
| β = 0.08: speed there [km/s] | 8.3968 | 8.3987 | +1.9e-03 | 3.0e-03 |
| β = 0.08: inclination [°] | 6.3 | 6.3 | -2.9e-02 | 1.0e-01 |
| β = 0.199: smallest distance [km] | 6,562.2 | 6,561.6 | -5.8e-01 | 2.0e+00 |
| β = 0.199: speed there [km/s] | 11.0570 | 11.0586 | +1.6e-03 | 3.0e-03 |
| β = 0.199: inclination [°] | 15.7 | 15.7 | -4.6e-02 | 1.0e-01 |
| β = 0.199: speed without the Moon's mass [km/s] | 10.990 | 10.991 | +9.8e-04 | 2.0e-03 |
| β = 0.2: smallest distance [km] | 6,514.0 | 6,513.5 | -5.0e-01 | 2.0e+00 |
| β = 0.2: speed there [km/s] | 11.0990 | 11.0996 | +6.5e-04 | 3.0e-03 |

## Transfer to a Sun–Earth halo orbit with the amplitude of the ISEE-3 orbit

Page: Reaching an orbit. Source: Howell, Barden and Lo, Application of Dynamical Systems Theory to Trajectory Design for a Libration Point Mission, J. Astronaut. Sci. 45(2), 161–178 (1997), Fig. 3.

The insertion manoeuvre into an L1 halo orbit with an amplitude of 120,000 km normal to the ecliptic. Its stable manifold does not reach the altitude of a parking orbit, so that this manoeuvre is required. Halo computes the transfer with the smallest Δv from a circular orbit at 185 km; the paper does not print the altitude or the flight time.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Insertion manoeuvre [m/s] | 20.8 | 20.8 | +4.0e-03 | 3.0e-01 |

## Station-keeping on a halo orbit near the Moon

Page: Periodic orbits. Source: Parker and Anderson, Low-Energy Lunar Trajectory Design, JPL Deep Space Communications and Navigation Series (2013), Table 6-5.

Annual station-keeping cost of a southern L2 halo orbit with an out-of-plane amplitude of 10,000 km. A manoeuvre at each crossing of $y=0$ is computed such that $\dot{x}$ is zero at the second or third crossing after it. Errors: 100 m, 1 mm/s and 2 mm/s for the manoeuvre. The book uses a model with the ephemeris positions of the Sun, the Earth and the Moon, Halo in the circular three-body problem, so a difference of some per cent is expected. The book's row for the first crossing is not compared: that cost is caused by the eccentricity of the orbit of the Moon, which is not included in the model of Halo. Tab Station-keeping.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Second crossing: cost in a year [m/s] | 3.11 | 3.09 | -1.4e-02 | 2.0e-01 |
| Second crossing: average manoeuvre [m/s] | 0.0643 | 0.0640 | -3.1e-04 | 4.0e-03 |
| Second crossing: standard deviation of the manoeuvres [m/s] | 0.0525 | 0.0520 | -5.4e-04 | 3.0e-03 |
| Third crossing: cost in a year [m/s] | 3.23 | 3.09 | -1.4e-01 | 2.0e-01 |
| Third crossing: average manoeuvre [m/s] | 0.0667 | 0.0640 | -2.7e-03 | 4.0e-03 |
| Third crossing: standard deviation of the manoeuvres [m/s] | 0.0522 | 0.0520 | -2.3e-04 | 3.0e-03 |

## Lunar flyby trajectory with one manoeuvre, computed by GMAT

Page: Your own trajectory. Source: NASA GMAT R2026a, script in tools/gmat_compare/make_flight.py, planets from DE421.

A trajectory from low Earth orbit past the Moon was propagated with GMAT and written as a CCSDS OEM. The file contains the states immediately before and after the manoeuvre, and their difference is the $\Delta v$. Both states are omitted here, so that the manoeuvre lies between two points two minutes apart, and Halo determines its epoch and its components from the neighbouring points. The first state is then propagated with the model of Halo and this manoeuvre. GMAT also provides one state relative to the Moon and one in its axes that rotate with the Earth and the Moon. The velocity of GMAT in these axes does not contain the slow rotation of the orbital plane of the Moon, $\omega_x$, and it is therefore compared without this term; with the term, the velocity of Halo is the time derivative of the position.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Manoeuvre, x component [m/s] | 12.0000 | 12.0000 | +2.0e-06 | 1.0e-03 |
| Manoeuvre, y component [m/s] | -10.0000 | -10.0000 | +1.1e-06 | 1.0e-03 |
| Manoeuvre, z component [m/s] | -5.0000 | -5.0000 | +6.6e-07 | 1.0e-03 |
| Epoch of the manoeuvre [s after the start] | 108,417.00 | 108,417.00 | +6.2e-04 | 1.0e-02 |
| Distance from the Earth after nine days [km] | 243,956.2 | 243,955.7 | -4.9e-01 | 2.0e+00 |
| Relative to the Moon, x [km] | -55,993.558 | -55,993.558 | -1.3e-05 | 2.0e-03 |
| Relative to the Moon, y [km] | 60,313.589 | 60,313.589 | +2.2e-05 | 2.0e-03 |
| Relative to the Moon, z [km] | 22,872.889 | 22,872.889 | +8.9e-06 | 2.0e-03 |
| Rotating axes, x [km] | 379,048.149 | 379,048.149 | -5.6e-06 | 2.0e-03 |
| Rotating axes, y [km] | 83,319.250 | 83,319.250 | +2.6e-05 | 2.0e-03 |
| Rotating axes, z [km] | -176.459 | -176.459 | -9.2e-09 | 2.0e-03 |
| Rotating axes, x component of the velocity [km/s] | 0.42350957 | 0.42350957 | +5.0e-11 | 2.0e-08 |
| Rotating axes, y component of the velocity [km/s] | -0.75892804 | -0.75892804 | +3.1e-11 | 2.0e-08 |
| Rotating axes, z component of the velocity [km/s] | 0.01333196 | 0.01333196 | -1.9e-14 | 2.0e-08 |

## Trajectories computed by NASA GMAT

Page: Model fidelity. Source: General Mission Analysis Tool (GMAT) R2026a, NASA Goddard Space Flight Center: PrinceDormand78, accuracy 1e-13, DE421.

The same initial state, bodies, gravitational parameters and ephemeris (DE421) in both programs. The published column is GMAT's distance from the central body at the end. tools/gmat_compare holds the scripts; tests/test_gmat.py compares the complete trajectories.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| GEO with Moon and Sun point masses (DE421), 10 days: final distance [km] | 42,154.652366 | 42,154.652366 | -2.5e-09 | 1.0e-03 |
| CAPSTONE NRHO about the Moon (Earth, Sun), one period 6.5 days: final distance [km] | 54,405.535678 | 54,405.535675 | -3.7e-06 | 1.0e-03 |
| Heliocentric Earth-Mars arc 10 d after departure (Earth, Moon, Venus, Mars, Jupiter), 200 days: final distance [km] | 223,980,854.941498 | 223,980,854.942862 | +1.4e-03 | 3.0e-03 |
| Low Earth orbit to the Moon, past it at 100 km, and three days on: final distance [km] | 295,994.896455 | 295,994.896443 | -1.2e-05 | 1.0e-03 |
| Earth-Moon (3,1) cycler, one period of 64 days: final distance [km] | 394,260.460448 | 394,260.460311 | -1.4e-04 | 3.0e-03 |
| Geostationary orbit with the pressure of the sunlight, in June: final distance [km] | 42,164.346496 | 42,164.346496 | -9.3e-10 | 1.0e-03 |
| Geostationary orbit with the pressure of the sunlight and the Earth's shadow, in March: final distance [km] | 42,164.039658 | 42,164.039658 | -1.4e-07 | 1.0e-03 |
| Low orbit in the turning gravity field of degree and order 4: final distance [km] | 6,729.664105 | 6,729.664105 | +1.1e-07 | 1.0e-03 |

## Propagation with the DE440 ephemeris

Page: Model fidelity. Source: ESA GODOT 1.20.1, states computed with the same ephemeris file and GM values (tools/godot_compare).

Final position after the same initial state. The published column is GODOT's distance from the central body.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| GEO with Moon and Sun point masses (DE440), 10 days: final distance [km] | 42,154.652366 | 42,154.652366 | -5.9e-09 | 1.0e-03 |
| CAPSTONE NRHO about the Moon (Earth, Sun), one period 6.5 days: final distance [km] | 54,405.535627 | 54,405.535627 | +9.6e-09 | 1.0e-03 |
| Heliocentric Earth–Mars arc 10 d after departure (Earth, Moon, Venus, Mars, Jupiter), 200 days: final distance [km] | 223,980,854.929882 | 223,980,854.929939 | +5.7e-05 | 3.0e-03 |

## Published trajectories of the Cassini2 problem

Page: Interplanetary. Source: ESA Advanced Concepts Team, Global Trajectory Optimisation Problems, Cassini2: five of the solutions listed there, www.esa.int/gsp/ACT/projects/gtop/cassini2.

Earth, Venus, Venus, Earth, Jupiter, Saturn, with one deep-space manoeuvre on each leg. Halo computes the cost of each published trajectory: launch $v_\infty$, manoeuvres and arrival $v_\infty$. The planets move as in the published problem and not as in DE440.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Vinkó and Izzo, March 2008 [km/s] | 8.924 | 8.924 | +1.0e-05 | 1.0e-03 |
| Addis, Cassioli, Locatelli and Schoen, May 2008 [km/s] | 8.530 | 8.530 | +2.8e-04 | 1.0e-03 |
| Vasile, Minisci and Locatelli, July 2008 [km/s] | 8.409 | 8.409 | +1.8e-04 | 1.0e-03 |
| Addis, Cassioli, Locatelli and Schoen, September 2008 [km/s] | 8.405 | 8.406 | +6.8e-04 | 1.0e-03 |
| Vasile, Minisci and Locatelli, July 2008, second solution [km/s] | 8.385 | 8.385 | +1.5e-04 | 1.0e-03 |

## Integrators against REBOUND

Page: Numerical integrators. Source: REBOUND 5.2.5, Rein and Liu, A&A 537 (2012) A128; WHFast: Rein and Tamayo, MNRAS 452 (2015) 376; IAS15: Rein and Spiegel, MNRAS 446 (2015) 1424.

The same initial state and the same steps in both programs. The published column is REBOUND's distance from the central body at the end. With the same method only the rounding differs. In the last row REBOUND integrates the planets too, while Halo takes them from DE440. tools/rebound_compare holds the scripts.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Two bodies, leapfrog, 20 revolutions | 0.5003445453 | 0.5003445453 | +1.0e-13 | 1.0e-10 |
| Two bodies, leapfrog of order 4 | 0.5000026113 | 0.5000026113 | -1.1e-16 | 1.0e-10 |
| Two bodies, leapfrog of order 6 | 0.5000000057 | 0.5000000057 | +4.0e-15 | 1.0e-10 |
| Two bodies, leapfrog of order 8 | 0.5000000000 | 0.5000000000 | +1.4e-15 | 1.0e-10 |
| Asteroid 3:2 with Jupiter, Wisdom–Holman, 200 revolutions | 0.8287493426 | 0.8287493426 | -5.3e-11 | 1.0e-08 |
| Distant retrograde orbit, 5 revolutions, against IAS15 | 0.9486887066 | 0.9486887066 | +1.2e-13 | 1.0e-10 |
| Halo orbit at L2, 1 revolution, against IAS15 | 1.1245949504 | 1.1245949504 | +3.1e-12 | 1.0e-10 |
| Comet Oterma, 1950 to 1970, past Jupiter at 0.1 au [au] | 8.1854424 | 8.1854439 | +1.6e-06 | 1.0e-05 |

## Resonant orbits of the JPL catalogue

Page: Poincaré map. Source: JPL Three-Body Periodic Orbit Catalog, resonant families 2:1 and 3:1, ssd.jpl.nasa.gov/tools/periodic_orbits.html (values read in 2026).

Only the Jacobi constant and the resonance are given to Halo. It finds the orbits, and the period and the stability index $(|\lambda|+1/|\lambda|)/2$ are compared with the catalogue.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| 2:1 at C = 3.1500: period | 6.021622493 | 6.021622493 | +1.4e-12 | 1.0e-08 |
| 2:1 at C = 3.1500: stability index | 1.0000 | 1.0000 | +0.0e+00 | 2.0e-04 |
| 3:1 at C = 3.1500: period | 6.472699199 | 6.472699199 | +9.8e-13 | 1.0e-08 |
| 3:1 at C = 3.1500: stability index | 6.0668 | 6.0668 | -2.6e-06 | 2.0e-04 |
| 3:1 at C = 3.0200: period | 6.377989711 | 6.377989711 | -3.5e-14 | 1.0e-08 |
| 3:1 at C = 3.0200: stability index | 8.4228 | 8.4228 | -8.7e-06 | 2.0e-04 |
| 3:1 at C = 2.9000: period | 6.330016940 | 6.330016940 | -2.6e-13 | 1.0e-08 |
| 3:1 at C = 2.9000: stability index | 8.1792 | 8.1791 | -8.5e-05 | 2.0e-04 |

## Manoeuvre epoch and Δv of ESA's tutorial

Page: Optimising a manoeuvre. Source: GODOT tutorials 2, Optimisation, Burn epoch and delta-v trade, European Space Agency (ESOC), with GODOT 1.20.1.

The same first orbit, target and direction. GODOT computes the manoeuvre with Newton's method and automatic derivatives, Halo from a quadratic equation. The first row is printed in the tutorial; the others come from running it. At 0.4, 0.5 and 0.9 periods the seven iterations of the tutorial do not reach the target, so that these times are omitted.

| Quantity | Published | Halo | Difference | Allowed |
| --- | ---: | ---: | ---: | ---: |
| Manoeuvre after 0.2 periods [m/s] | -107.713501 | -107.713501 | +1.6e-12 | 1.0e-04 |
| Manoeuvre after 0.1 periods [m/s] | -112.685109 | -112.685109 | +3.4e-13 | 1.0e-04 |
| Manoeuvre after 0.3 periods [m/s] | -160.817929 | -160.817929 | -5.0e-12 | 1.0e-04 |
| Manoeuvre after 0.6 periods [m/s] | 117.399989 | 117.399968 | -2.1e-05 | 1.0e-04 |
| Manoeuvre after 0.7 periods [m/s] | 107.741371 | 107.741371 | +9.2e-13 | 1.0e-04 |
| Manoeuvre after 0.8 periods [m/s] | 152.196533 | 152.196533 | -1.2e-12 | 1.0e-04 |

## Comparisons with other software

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
| Period, stability and size of the stored families that are in the catalogue: axial about L1, L2, L3 and L4, butterfly, dragonfly, short-period, long-period and vertical about L4, distant and low prograde. The others are checked to close, or to stay on their torus, with another integrator, and the orbit at which a branch begins is computed again | JPL's orbit catalogue; SciPy's DOP853 | `tests/test_special_orbits.py` |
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
- The cost of station-keeping is an estimate. It depends on the assumed errors of navigation and manoeuvres and on the orbit.
- Halo does not regularise the equations of motion. Orbits that pass very close to the centre of a primary lose accuracy, and their correction may not converge.
- Rocket capacities are the published ones, interpolated between the published energies and never extrapolated.
- Halo is not flight software.
