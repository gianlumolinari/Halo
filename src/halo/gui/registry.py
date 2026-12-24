"""Page registry: one list drives the sidebar (groups and order).

Each entry is (group, module, class name). Modules are imported on demand, so
the registry can be read without Qt (e.g. to list pages in docs or tests).
"""
from __future__ import annotations

from importlib import import_module

GROUPS = [
    ("", [
        ("welcome", "WelcomePage"),
    ]),
    ("Explore", [
        ("atlas_page", "SolarSystemAtlasPage"),
        ("missions_page", "MissionsPage"),
        ("own_page", "OwnTrajectoryPage"),
    ]),
    ("Design", [
        ("orbit_basics", "OrbitBasicsPage"),
        ("transfer", "TransferPage"),
        ("moon_tours", "MoonToursPage"),
    ]),
    ("Three-body", [
        ("cr3bp_pages", "CR3BPPage"),
        ("poincare_page", "PoincarePage"),
        ("connections", "ConnectionsPage"),
        ("orbit_transfer_page", "OrbitTransferPage"),
        ("orbits", "CyclersPage"),
        ("fidelity_page", "ModelFidelityPage"),
    ]),
    ("Launch", [
        ("launch_vehicles", "LaunchVehiclePage"),
    ]),
    ("Learn", [
        ("frames_page", "FramesPage"),
        ("correction_page", "CorrectionPage"),
        ("manifold_page", "ManifoldStepsPage"),
        ("integrators_page", "IntegratorsPage"),
        ("burn_page", "BurnSearchPage"),
        ("papers_page", "PapersPage"),
    ]),
]

# Pages of earlier versions, for sessions and links that still name them.
PAGE_ALIASES: dict[str, str] = {
    "NEOPage": "SolarSystemAtlasPage",
    "HeteroclinicPage": "ConnectionsPage",
    "ManifoldDeparturePage": "ConnectionsPage",
    "MapsPage": "PoincarePage",
    "CislunarPage": "CR3BPPage",
    "DiscoveryStudioPage": "CyclersPage",
    "DiscoveryPage": "CyclersPage",
    "ToriPage": "CR3BPPage",
    "EphemerisComparePage": "ModelFidelityPage",
    "LowThrustPage": "TransferPage",
    "SummaryPage": "TransferPage",
    "TrajectoryBuilderPage": "TransferPage",
}


def page_classes():
    """[(group, [Page subclasses])] in navigation order."""
    out = []
    for group, entries in GROUPS:
        out.append((group, [getattr(import_module(f"{__package__}.{mod}"), cls) for mod, cls in entries]))
    return out


def names():
    """Class names in navigation order (no Qt import)."""
    return [cls for _, entries in GROUPS for _, cls in entries]
