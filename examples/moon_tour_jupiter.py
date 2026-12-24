"""Moon tours, classical tools (halo.tours): the Galilean Tisserand graph, a
Ganymede pump-down drawn on it, and the same for Titan at Saturn.

    python examples/moon_tour_jupiter.py

writes moon_tour_tisserand.png and prints the two sequences.
The starting orbits and excess speeds are illustrative, not a flown tour.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from halo import tours

DAY = 86400.0
FIG = "moon_tour_tisserand.png"
COLOURS = {"IO": "#d98c1f", "EUROPA": "#3b7dd8", "GANYMEDE": "#2a9d5c", "CALLISTO": "#8a5fbf",
           "TITAN": "#c2573a", "RHEA": "#3b7dd8", "DIONE": "#2a9d5c", "TETHYS": "#8a5fbf", "ENCELADUS": "#555555"}


def panel(ax, system, moons, levels, moon_name, vinf, period_start, period_target, alt_min):
    R = system.radius
    graph = tours.tisserand_graph(system, levels, moons=moons, n=361)
    for name in moons:
        for k, c in enumerate(graph[name]):
            ax.plot(c["ra"] / R, c["rp"] / R, color=COLOURS[name], lw=0.9,
                    label=name.title() if k == 0 else None)
        ax.plot(system[name].sma / R, system[name].sma / R, "o", color=COLOURS[name], ms=5)
    moon = system[moon_name]
    seq = tours.pump_sequence(moon, vinf, period_start, period_target, alt_min=alt_min,
                              n_max=30, m_max=6, planet_radius=R)
    start = tours.vinf_to_orbit(moon, vinf, tours.pump_for_period(moon, vinf, period_start))
    ra = [start["ra"] / R] + [leg["ra"] / R for leg in seq["legs"]]
    rp = [start["rp"] / R] + [leg["rp"] / R for leg in seq["legs"]]
    ax.plot(ra, rp, "-", color="k", lw=1.4, marker="s", ms=4, label=f"{moon_name.title()} pump-down")
    for leg in seq["legs"]:
        ax.annotate(f"{leg['n']}:{leg['m']}", (leg["ra"] / R, leg["rp"] / R), textcoords="offset points",
                    xytext=(5, 5), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel(f"apoapsis radius [{system.planet.title()} radii]")
    ax.set_ylabel(f"periapsis radius [{system.planet.title()} radii]")
    ax.set_title(f"{system.planet.title()}: v∞ contours {levels[0]:g}–{levels[-1]:g} km/s, "
                 f"{moon_name.title()} at {vinf:g} km/s", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    print(f"\n{system.planet.title()} / {moon_name.title()}: v_inf {vinf} km/s, flyby altitude >= {alt_min:g} km, "
          f"largest turn {np.degrees(seq['max_turn']):.2f} deg")
    print("  res   period [d]   rp [R]   turn [deg]   flyby alt [km]   elapsed [d]")
    for leg in seq["legs"]:
        print(f"  {leg['n']:>2}:{leg['m']:<2} {leg['period'] / DAY:10.2f} {leg['rp'] / R:8.2f} "
              f"{np.degrees(leg['turn']):11.2f} {leg['flyby_altitude']:15.0f} {leg['t_cumulative'] / DAY:12.1f}")
    return seq


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    jup = tours.MoonSystem.system("jupiter")
    panel(axes[0], jup, ["EUROPA", "GANYMEDE", "CALLISTO"], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
          "GANYMEDE", 6.0, 200 * DAY, 14.4 * DAY, 300.0)
    axes[0].set_xlim(8, 300)
    axes[0].set_ylim(4, 30)
    sat = tours.MoonSystem.system("saturn")
    panel(axes[1], sat, ["DIONE", "RHEA", "TITAN"], [1.0, 2.0, 3.0, 4.0, 5.0, 5.5],
          "TITAN", 5.5, 150 * DAY, 16.5 * DAY, 1000.0)
    axes[1].set_xlim(5, 300)
    axes[1].set_ylim(1, 22)
    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    print(f"\nwrote {FIG}")


if __name__ == "__main__":
    main()
