# Stability of Earth–Moon cyclers

How wide is a stable interval when its two boundaries are measured at the far-side lunar passage? Halo finds **about 4.62 metres** on a local planar branch of the Earth–Moon (2,1) family. Tables 3 and 4 of [Ross and Roberts-Tsoukkas, AAS 25-621 (2025)](https://ross.aoe.vt.edu/papers/ross-roberts-tsoukkas-2025-AAS-25-621.pdf#page=12) give **4.23 kilometres** for the largest stable subfamily.

The open question is whether these measurements refer to the same branch, stability interval and passage. The calculation below does not establish which interval is largest.

![Computed far-side distance offsets and planar stability indices](figures/research_window.jpg)

## Reproduce the comparison

Use the [source version of Halo](../README.md#the-application-from-source). These experiments were added after the 0.12.0 installer. The three-body calculations here run offline.

* In **Cyclers → Cycler papers**, choose **(2,1) window • 2025** and press **Compute**. The diamonds mark the two planar stability boundaries.
* From an installed checkout, run [the Python example](../examples/cycler_stability.py) to print the states, periods, indices and distance offsets.

    python examples/cycler_stability.py

The planar circular restricted three-body model uses μ = 0.012150584270572 and a distance unit of 384,400 km. The synodic frame is barycentric. A start has y = ẋ = z = ż = 0. The pair (2,1) counts section crossings in the paper's convention. It is distinct from a 2:1 period resonance.

1. Start a 4,000-point search at C = 3.129389531092325 − 0.0002. Correct symmetric orbits and continue in both directions. This search uses the published maximum as a starting reference.
2. Locate a local interval with a near-zero planar index close to the reported C. Refine the two planar boundaries, ν = +1 and −1, by correcting intermediate family members. The [continuation code](../src/halo/discovery.py) uses the state transition matrix and reflection symmetry.
3. Measure the distance to the Moon at the far-side perpendicular crossing at T/2. The difference between endpoint distances is 384,400 × |x₊(T₊/2) − x₋(T₋/2)| km. A constant radius cancels when taking the difference of altitudes.

| Quantity | AAS Table 3 | Local Halo run |
| --- | ---: | ---: |
| C near ν = 0 | 3.129389531088256 | 3.129389531087804 |
| Period [TU] | 19.44043166795154 | 19.44016150256 |
| Perilune span [km] | 4.23 | ≈ 0.004616 |

One central start is x₀ ≈ 0.7237335471371291 and ẏ₀ ≈ 0.4137708237040935. The period difference and narrow interval make identification sensitive. The digits are supplied to help reproduce the calculation. They are not an error bound. This one-parameter span is neither a navigation tolerance nor a measure of the area filled by invariant curves.

## Planar and vertical stability

[Stable ballistic prograde cyclers in the three-body problem](https://doi.org/10.1103/6jy8-bls1), Ross and Roberts-Tsoukkas (2026), gives six representative states in Table I. In **Cycler papers → Table I • 2026**, select any row to plot the trajectory. Halo reconstructs the negative initial y velocity from the printed Jacobi constant and integrates to the printed half-period without differential correction.

![Table I data with independently evaluated planar and vertical indices](figures/research_ross.jpg)

The table shows the half-period symmetry residual ‖(y, ẋ)‖ and compares both indices. The reflected geometry assumes half-period closure. All six classifications agree in this run. Two planar values differ beyond the printed rounding, especially μ = 0.001. The residual and sensitivity of the monodromy matrix deserve examination before attributing the differences to a cause.

* **Mass ratio** varies μ locally at fixed x₀ + μ. The corrector adjusts ẏ₀ and half-period, reduces the step on failure and may stop before the target. This path does not enforce stability.
* **Return map** perturbs x at fixed C and follows downward crossings of y = 0. Zoom out to see returns beyond the initial viewport. Finite returns alone cannot demonstrate nonlinear stability.
* **Cyclers → Family** displays planar and vertical indices in continuation order for planar families. The plotted samples may miss narrow windows. The separate 2025 **Checks** entry evaluates saved orbits and does not measure interval widths.
