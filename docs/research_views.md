# From a reference mission to a flyby design

In **Missions**, select JUICE, Galileo, Cassini or Europa Clipper and choose **Analyse moon flybys**. Select an encounter in the table or on the graph. **View in Missions** returns to the nearest frame. In the mission view, **Spacecraft** isolates the model. Pause rotation to inspect the geometry, choose a lighting preset and save the view as a PNG. Lighting presets are illustrative.

![JUICE reference encounters plotted on a Tisserand graph](figures/research_encounters.jpg)

**JUICE · CReMA 5.2 / SPICE** contains 35 hyperbolic encounters below 60,000 km altitude from July 2031 to December 2034. The offline values are [computed](../tools/rebuild_crema_encounters.py) from ESA's planned trajectory using the kernels named in the [JUICE example](../examples/juice_tour_flybys.py). The timeline options instead interpolate the bundled mission samples near listed events. These approximations can differ considerably at close passes. Use the SPICE series for the JUICE model comparison.

The graph overlays a coplanar constant-v∞ curve on planet-centred osculating orbits. Choose 12, 24 or 48 hours after closest approach for the osculating reference period. The patched period uses the local outgoing asymptote added to the moon velocity. Missing periods include unbound or unavailable states. Resonance tags describe approximate timing between listed events. A missing encounter or intervening burn can change their interpretation.

In the B-plane, S follows the incoming asymptote, T is along S crossed with the moon's orbital normal, and R = S × T. The pump and crank view shows the permitted turn envelope for the chosen altitude floor. The two-hop tree screens resonances at fixed incoming crank. **Design from flyby** seeds the circular model for further study. The minimum-time solver computes its own planar chain. This is a preliminary design exercise.

## Periodic orbit families

![A halo family shaded by Jacobi constant](figures/research_orbits.jpg)

Change **Family appearance** to apply the same scale to 3D, top view, animation and the family diagram. Click a curve in the top view or a point on the diagram. The axis selectors include rotating initial conditions, sampled altitudes and maximum vertical amplitude. **Print figure** exports a light plot with a provenance file.

In **Compare**, add two orbits from families in the same system. Select a common C and a local seed for each branch, then **Match first pair**. **Trace manifolds** sends that corrected pair to the connections search using the current section settings. Inspect the position gap, velocity cost and flight time. Equal C alone does not establish a ballistic connection. Recomputing from the Connections form starts a new search with the form’s own inputs.

On **Poincaré map**, colour points by elapsed flight time or starting orbit. Clicking near a point retrieves the originating seed and displays its initial segment. A click in empty space starts a new orbit at the selected coordinates.

See also [the cycler comparison](cycler_stability.md).
