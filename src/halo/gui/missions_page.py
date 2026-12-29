"""Missions page: where real spacecraft flew, next to a 3D model of the spacecraft.

Trajectories are the bundled JPL Horizons and ESA SPICE data of `halo.mission_kernels`.
"""
from __future__ import annotations

import html
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..mission_kernels import PLANNED, et_to_utc_str, has_mission_kernel, load_mission_kernel, missions_visiting, predicted_from
from .common import Page, _button
from .views import Animation, Scene3D, Table

AU = 149597870.7

# key: name, agency, launch, rocket, mass at launch, atlas body where it is listed (None: from its trajectory)
SPACECRAFT = {
    "apophis2029": ("Asteroid Apophis, April 2029", "", "13 Apr 2029: passes the Earth", "", "", None),
    "artemis2": ("Artemis II (Orion)", "NASA", "April 2026", "SLS Block 1", "", None),
    "artemis_themis": ("ARTEMIS (THEMIS)", "NASA", "17 Feb 2007", "Delta II", "126 kg each", None),
    "bepicolombo": ("BepiColombo", "ESA, JAXA", "20 Oct 2018", "Ariane 5", "4,100 kg", None),
    "capstone": ("CAPSTONE", "NASA, Advanced Space", "28 Jun 2022", "Electron", "25 kg", None),
    "cassini": ("Cassini–Huygens", "NASA, ESA, ASI", "15 Oct 1997", "Titan IVB–Centaur", "5,712 kg", None),
    "dart": ("DART", "NASA", "24 Nov 2021", "Falcon 9", "610 kg", None),
    "dawn": ("Dawn", "NASA", "27 Sep 2007", "Delta II Heavy", "1,218 kg", None),
    "deep_impact": ("Deep Impact", "NASA", "12 Jan 2005", "Delta II", "about 1,000 kg with the impactor", None),
    "equuleus": ("EQUULEUS", "JAXA, University of Tokyo", "16 Nov 2022", "SLS Block 1", "about 11 kg", None),
    "europa_clipper": ("Europa Clipper", "NASA", "14 Oct 2024", "Falcon Heavy", "about 6,000 kg", None),
    "gaia": ("Gaia", "ESA", "19 Dec 2013", "Soyuz–Fregat", "2,029 kg", None),
    "galileo": ("Galileo", "NASA", "18 Oct 1989", "Space Shuttle with IUS", "2,562 kg with the probe", None),
    "genesis": ("Genesis", "NASA", "8 Aug 2001", "Delta II", "636 kg", None),
    "hayabusa": ("Hayabusa", "JAXA", "9 May 2003", "M-V", "510 kg", None),
    "hayabusa2": ("Hayabusa2", "JAXA", "3 Dec 2014", "H-IIA", "609 kg", None),
    "hera": ("Hera", "ESA", "7 Oct 2024", "Falcon 9", "1,128 kg", None),
    "juice": ("JUICE", "ESA", "14 Apr 2023", "Ariane 5", "6,070 kg", None),
    "juno": ("Juno", "NASA", "5 Aug 2011", "Atlas V 551", "3,625 kg", None),
    "jwst": ("James Webb Space Telescope", "NASA, ESA, CSA", "25 Dec 2021", "Ariane 5", "about 6,200 kg", None),
    "lucy": ("Lucy", "NASA", "16 Oct 2021", "Atlas V 401", "1,550 kg", None),
    "mars_express": ("Mars Express", "ESA", "2 Jun 2003", "Soyuz–Fregat", "1,223 kg", None),
    "messenger": ("MESSENGER", "NASA", "3 Aug 2004", "Delta II Heavy", "1,108 kg", None),
    "mmx": ("MMX", "JAXA", "2026 launch window", "H3", "about 4,000 kg", None),
    "near": ("NEAR Shoemaker", "NASA", "17 Feb 1996", "Delta II", "805 kg", None),
    "new_horizons": ("New Horizons", "NASA", "19 Jan 2006", "Atlas V 551", "478 kg", None),
    "osiris": ("OSIRIS-REx", "NASA", "8 Sep 2016", "Atlas V 411", "2,110 kg", None),
    "parker": ("Parker Solar Probe", "NASA", "12 Aug 2018", "Delta IV Heavy", "685 kg", None),
    "pioneer10": ("Pioneer 10", "NASA", "March 1972", "Atlas–Centaur", "258 kg", None),
    "psyche": ("Psyche", "NASA", "13 Oct 2023", "Falcon Heavy", "about 2,750 kg", None),
    "rosetta": ("Rosetta", "ESA", "2 Mar 2004", "Ariane 5", "about 3,000 kg with Philae", None),
    "stardust": ("Stardust", "NASA", "7 Feb 1999", "Delta II", "385 kg", None),
    "ulysses": ("Ulysses", "ESA, NASA", "6 Oct 1990", "Space Shuttle with IUS and PAM-S", "370 kg", None),
    "voyager1": ("Voyager 1", "NASA", "5 Sep 1977", "Titan IIIE–Centaur", "825 kg", None),
    "voyager2": ("Voyager 2", "NASA", "20 Aug 1977", "Titan IIIE–Centaur", "825 kg", None),
    "hubble": ("Hubble Space Telescope", "NASA, ESA", "24 Apr 1990", "Space Shuttle", "11,110 kg", None),
    "iss": ("International Space Station", "NASA, Roscosmos, ESA, JAXA, CSA", "from 20 Nov 1998", "", "about 420,000 kg", None),
    "euclid": ("Euclid", "ESA", "1 Jul 2023", "Falcon 9", "2,160 kg", None),
    "roman": ("Nancy Grace Roman Space Telescope", "NASA", "30 Aug 2026", "Falcon Heavy", "", None),
    "tess": ("TESS", "NASA", "18 Apr 2018", "Falcon 9", "362 kg", None),
    "lro": ("Lunar Reconnaissance Orbiter", "NASA", "18 Jun 2009", "Atlas V 401", "1,916 kg", None),
    "mro": ("Mars Reconnaissance Orbiter", "NASA", "12 Aug 2005", "Atlas V 401", "2,180 kg", None),
    "lisa_pathfinder": ("LISA Pathfinder", "ESA", "3 Dec 2015", "Vega", "about 1,900 kg", None),
    "smart_1": ("SMART-1", "ESA", "27 Sep 2003", "Ariane 5", "367 kg", None),
    "soho": ("SOHO", "ESA, NASA", "2 Dec 1995", "Atlas IIAS", "1,850 kg", None),
    "solar_orbiter": ("Solar Orbiter", "ESA, NASA", "10 Feb 2020", "Atlas V 411", "1,800 kg", None),
    # no trajectory in Halo, 3D model only
    "hiten": ("Hiten", "ISAS", "24 Jan 1990", "Mu-3S-II", "197 kg", "moon"),
    "cubesat_3u": ("3U CubeSat", "", "", "", "about 4 kg", "earth"),
    "cubesat_6u": ("6U CubeSat", "", "", "", "about 12 kg", "earth"),
}
# what the trajectory shows, in two or three sentences
NOTES = {
    "apophis2029": "The asteroid Apophis passes 31,600 km above the Earth on 13 April 2029, closer than the geostationary satellites. The Earth's gravity "
                   "bends its path and changes its orbit about the Sun, as in the flyby of a spacecraft.",
    "artemis2": "A free return: after the burn that leaves Earth orbit, the gravity of the Moon alone turns Orion round and sends it back to the Earth.",
    "artemis_themis": "Two satellites of the THEMIS mission were moved from Earth orbit to the Moon. One of them, ARTEMIS-P1, was the first spacecraft to orbit "
                      "the Earth–Moon points L2 and L1, in 2010 and 2011.",
    "bepicolombo": "A spacecraft gains speed as it falls towards the Sun, and must lose it again to stop at Mercury. BepiColombo does this with one flyby of the "
                   "Earth, two of Venus and six of Mercury, and with electric propulsion.",
    "capstone": "The first spacecraft on a near-rectilinear halo orbit, the one chosen for the Gateway station. It went far beyond the Moon, where the Sun's "
                "gravity raised its perigee, and came back with a small burn to make.",
    "cassini": "Too heavy to fly straight to Saturn, Cassini gained speed at Venus twice, at the Earth and at Jupiter. In orbit about Saturn, the flybys of "
               "Titan did most of the work of changing the orbit.",
    "dart": "DART hit Dimorphos, the moon of the asteroid Didymos, on 26 September 2022 at 6.1 km/s. The impact shortened the moon's orbit of 11.9 hours by "
            "about half an hour. The second trajectory shows the last seconds, with both bodies in their true size and shape.",
    "dawn": "The first spacecraft to orbit two bodies other than the Earth: it reached Vesta in 2011, left it, and reached Ceres in 2015. Its ion engines "
            "gave about 11 km/s in all.",
    "deep_impact": "It released an impactor in front of comet Tempel 1 in July 2005. The spacecraft then used flybys of the Earth to meet a second comet, "
                   "Hartley 2, in November 2010.",
    "equuleus": "A 6U CubeSat launched with Artemis I. A flyby of the Moon and the gravity of the Sun were to take it to the Earth–Moon point L2 with very "
                "little propellant; contact was lost in May 2023, on the way.",
    "europa_clipper": "The radiation near Europa is too strong for a long stay. The spacecraft therefore orbits Jupiter and passes Europa almost 50 times; "
                      "flybys of Ganymede and Callisto shape the tour.",
    "gaia": "Gaia measured the positions of almost two billion stars from an orbit about the Sun–Earth point L2, 1.5 million km from the Earth.",
    "galileo": "Galileo passed Venus once and the Earth twice to gain the speed for Jupiter. It then toured the moons: every flyby set up the next one.",
    "genesis": "Genesis collected the solar wind on a halo orbit about the Sun–Earth point L1 and came home by way of L2. The path follows the invariant "
               "manifolds of the halo orbit and needed very little propellant.",
    "hayabusa": "The first spacecraft that brought samples of an asteroid, Itokawa, to the Earth. Halo has the last part of its way home, which ended in June 2010.",
    "hayabusa2": "One flyby of the Earth and ion engines took it to the asteroid Ryugu. The samples landed in Australia in December 2020.",
    "hera": "Hera goes to see what the impact of DART did to Dimorphos. It passed Mars in March 2025.",
    "juice": "The first flyby of the Moon and the Earth in one pass, in August 2024. Venus and the Earth, twice, then give the speed for Jupiter. After a tour "
             "of three moons, JUICE is to go into orbit about Ganymede.",
    "juno": "A burn beyond the orbit of Mars brought Juno back to the Earth two years after launch, and this flyby sent it to Jupiter. There it flies long "
            "polar orbits that pass close to the planet, under the radiation belts.",
    "jwst": "The telescope needs the Sun and the Earth on the same side, behind its shield. A halo orbit about the Sun–Earth point L2 gives this, and never "
            "enters the Earth's shadow.",
    "lucy": "Two flybys of the Earth lead to the Trojan asteroids that run ahead of Jupiter, at L4. A third leads to those that follow it, at L5.",
    "mars_express": "An eccentric orbit, almost over the poles of Mars, that also reaches Phobos. Halo has the flyby of 3 March 2010, less than 70 km above "
                    "the moon's surface.",
    "messenger": "The first spacecraft to orbit Mercury, from March 2011. One flyby of the Earth, two of Venus and three of Mercury lowered the speed it "
                 "had to lose on arrival.",
    "mmx": "MMX is to fly near Phobos on a quasi-satellite orbit, a retrograde orbit of the three-body problem, land on it and bring samples home. Halo has "
           "the planned start of the cruise.",
    "near": "The first spacecraft to orbit an asteroid, and to land on one. A burn failed in December 1998, so it passed Eros without stopping; it came back "
            "and went into orbit in February 2000.",
    "new_horizons": "It left the Earth faster than any spacecraft before it and gained more speed at Jupiter. It passed Pluto in July 2015, after nine and a half years.",
    "osiris": "A flyby of the Earth one year after launch turned the orbit plane into that of Bennu. The samples landed in September 2023; the spacecraft, "
              "now called OSIRIS-APEX, goes on to Apophis.",
    "parker": "Seven flybys of Venus lowered the perihelion to 6.1 million km from the surface of the Sun. The speed there is about 190 km/s.",
    "pioneer10": "The first spacecraft to cross the asteroid belt and to pass Jupiter, in December 1973. The flyby sent it out of the Solar System.",
    "psyche": "Electric propulsion and one flyby of Mars take it to the asteroid of the same name.",
    "rosetta": "Three flybys of the Earth and one of Mars, over ten years, to arrive at comet 67P at a low speed. It was the first spacecraft to orbit a "
               "comet, and its lander Philae the first to touch one.",
    "stardust": "It flew through the dust around comet Wild 2 in January 2004, brought a sample to the Earth two years later, and went on to comet Tempel 1.",
    "ulysses": "No rocket could launch it straight over the poles of the Sun. One flyby of Jupiter turned its orbit to 80° from the ecliptic.",
    "voyager1": "Voyager 1 passed close to Titan. This bent its path out of the plane of the planets and ended its tour; no spacecraft is farther from the Sun.",
    "voyager2": "In the late 1970s the four giant planets stood so that each flyby led to the next. Voyager 2 is the only spacecraft that has visited Uranus and Neptune.",
    "hubble": "It orbits the Earth about 500 km high, at an inclination of 28.5°, the latitude of its launch site.",
    "iss": "It orbits the Earth about 420 km high, at an inclination of 51.6°, which launch sites in Florida and in Kazakhstan can both reach.",
    "euclid": "Euclid maps the galaxies from an orbit about the Sun–Earth point L2.",
    "roman": "Roman surveys the sky in the infrared from an orbit about the Sun–Earth point L2.",
    "tess": "TESS looks for planets of other stars. A flyby of the Moon put it on an orbit that takes half of the Moon's period; this 2:1 resonance keeps it "
            "stable for decades. In the frame that rotates with the Moon the orbit closes, and stays away from the Moon.",
    "lisa_pathfinder": "It tested how to keep two masses in free fall, for a later detector of gravitational waves. Its own engine raised the orbit in steps, "
                       "each burn at perigee, and then sent it to the Sun–Earth point L1.",
    "smart_1": "An ion engine with the thrust of the weight of a postcard took it to the Moon in 13 months, on a spiral of hundreds of revolutions. The "
               "gravity of the Moon helped at the end. It hit the Moon in September 2006.",
    "soho": "It has watched the Sun without a break from a halo orbit about the Sun–Earth point L1 since 1996. On the line to the Sun itself, the radio "
            "noise of the Sun would drown its signal.",
    "solar_orbiter": "Its period is in resonance with that of Venus, so that it meets the planet again and again. Each flyby tilts the orbit further, to see "
                     "the poles of the Sun.",
    "lro": "It has mapped the Moon from a polar orbit since 2009.",
    "hiten": "Japan's first spacecraft to the Moon practised flybys: ten of them, each changing the orbit about the Earth. In 1991 it reached the Moon a second "
             "time on a path that uses the gravity of the Sun, found by Belbruno and Miller when it had too little propellant for a normal transfer.",
    "mro": "It lowered its orbit about Mars by braking in the atmosphere, for five months in 2006.",
    "cubesat_3u": "Three units of 10 × 10 × 10 cm.",
    "cubesat_6u": "Six units of 10 × 10 × 10 cm.",
}
# the groups of the list
GROUPS = (
    ("Moon and Lagrange points", ("artemis2", "artemis_themis", "capstone", "equuleus", "genesis", "gaia", "jwst", "euclid", "hiten", "lisa_pathfinder", "lro", "roman", "smart_1", "soho")),
    ("Mercury, Venus and Mars", ("bepicolombo", "messenger", "mars_express", "mmx", "mro")),
    ("Outer planets", ("voyager1", "voyager2", "cassini", "galileo", "juno", "juice", "europa_clipper", "new_horizons", "pioneer10")),
    ("Asteroids and comets", ("rosetta", "dart", "hera", "dawn", "near", "hayabusa", "hayabusa2", "osiris", "lucy", "psyche", "deep_impact", "stardust",
                              "apophis2029")),
    ("Sun", ("parker", "solar_orbiter", "ulysses")),
    ("Earth orbit", ("hubble", "iss", "tess", "cubesat_3u", "cubesat_6u")),
)
# missions on orbits about a Lagrange point: the inputs of the Periodic orbits page
LAGRANGE = {"jwst": ("sun-earth", "L2", "halo-N"), "gaia": ("sun-earth", "L2", "halo-N"), "euclid": ("sun-earth", "L2", "halo-N"),
            "roman": ("sun-earth", "L2", "halo-N"), "genesis": ("sun-earth", "L1", "halo-N"), "soho": ("sun-earth", "L1", "halo-N"), "capstone": ("earth-moon", "L2", "halo-S"),
            "artemis_themis": ("earth-moon", "L2", "lyapunov")}
MODEL_OF = {"voyager1": "voyager", "voyager2": "voyager"}
# drawn from simple shapes in spacecraft_models.py; everything else needs a NASA mesh
DRAWN = {"cubesat_6u", "hera", "juice", "euclid", "hayabusa", "hayabusa2", "mmx", "mars_express", "bepicolombo", "equuleus",
         "capstone", "hiten", "genesis", "gaia", "artemis2", "dart", "lucy", "psyche"}
COLORS = {
    "sun": (255, 214, 96), "mercury": (176, 168, 160), "venus": (235, 199, 122), "earth": (77, 173, 255), "moon": (196, 204, 220),
    "mars": (235, 115, 82), "jupiter": (224, 184, 133), "saturn": (232, 208, 155), "uranus": (150, 220, 232),
    "neptune": (95, 145, 245), "io": (245, 212, 84), "europa": (168, 224, 255), "ganymede": (196, 181, 253),
    "callisto": (168, 162, 158), "titan": (230, 180, 90), "enceladus": (215, 230, 245), "phobos": (235, 185, 140),
    "deimos": (195, 180, 165), "miranda": (190, 200, 210), "ariel": (205, 215, 225), "umbriel": (140, 150, 165), "titania": (215, 200, 190),
    "oberon": (200, 170, 160), "triton": (240, 205, 195), "charon": (175, 170, 165), "pluto": (225, 200, 170), "rhea": (200, 205, 215), "dione": (180, 195, 215),
    "juventas": (244, 160, 200),
}
RADIUS = {"sun": 695700.0, "earth": 6371.0, "moon": 1737.4, "mars": 3389.5, "jupiter": 69911.0, "saturn": 58232.0,
          "uranus": 25362.0, "neptune": 24622.0, "pluto": 1188.3, "charon": 606.0, "ganymede": 2634.1, "didymos": 0.39, "dimorphos": 0.0755}


def _plain_source(s):
    """The name of a comet or an asteroid in place of the code that Horizons uses."""
    return s.replace("target 99942;", "asteroid 99942 Apophis")


def model_source(key):
    """Who made the 3D model that is shown, or None when there is no model."""
    from .nasa_meshes import esa_mesh, has_nasa_mesh
    k = MODEL_OF.get(key, key)
    if esa_mesh(k):
        return "ESA SciFleet"
    return "NASA 3D Resources" if has_nasa_mesh(k) else "simplified model drawn by Halo" if k in DRAWN else None


# the mission shown first where the alphabetical order would start with a flyby
MAIN = dict(mercury="messenger", mars="mars_express", moon="artemis2", jupiter="juno", earth="jwst")


def at_body(body):
    """Spacecraft keys listed for this body: trajectories first (a mission that stayed there before flybys), then models without one."""
    return sorted((k for k in missions_visiting(body) if k in SPACECRAFT), key=lambda k: k != MAIN.get(body)) + [k for k, s in SPACECRAFT.items() if s[5] == body]


@lru_cache(maxsize=1)
def _specs():
    return json.loads((Path(__file__).resolve().parents[1] / "data" / "spacecraft_specs.json").read_text(encoding="utf-8"))


def specs_html(key):
    """The table beside the model: who built it, launch, size, power, propulsion, instruments. Sources in data/spacecraft_specs.json."""
    _name, agency, launch, rocket, mass, _home = SPACECRAFT[key]
    s = _specs().get(MODEL_OF.get(key, key), dict(sources=[]))
    rows = [("Agency", agency), ("Launch", launch + (f", {rocket}" if rocket else "")), ("Mass at launch" if launch else "Mass", mass), ("Size", s.get("size")),
            ("Power", s.get("power")), ("Propulsion", s.get("propulsion")), ("Instruments", s.get("instruments"))]
    hosts = dict.fromkeys(u.split("/")[2].removeprefix("www.") for u in s["sources"])
    links = ", ".join(f"<a href='{html.escape(next(u for u in s['sources'] if u.split('/')[2].removeprefix('www.') == h))}'>{html.escape(h)}</a>" for h in hosts)
    return ("<table cellspacing='0'>" + "".join(f"<tr><td style='padding:2px 14px 2px 0;'><b>{a}</b></td><td style='padding:2px 0;'>{html.escape(b)}</td></tr>"
                                                  for a, b in rows if b)
            + "</table>" + (f"<p style='margin:5px 0 0 0; font-size:10px;'>Data: {links}</p>" if links else ""))


class MissionsPage(Page):
    title = "Missions"
    summary = "Flown and planned missions: the trajectory next to a 3D model of the spacecraft."

    def __init__(self, win):
        super().__init__(win, controls_width=(270, 330))
        self.bundle = self.phase = self._model = self._key = None
        self._spin = 25.0
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Spacecraft, agency or body")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._fill)
        self.list = QtWidgets.QListWidget()
        self.list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.list.setMinimumHeight(420)
        self.list.currentItemChanged.connect(self._picked)
        self.b_design = _button("Design a mission like this")
        self.b_design.clicked.connect(self.design)
        self.b_atlas = _button("See it in the atlas")
        self.b_atlas.clicked.connect(self.atlas)
        self.form.addWidget(self.search)
        self.form.addWidget(self.list, 100)
        self.inspect = _button("Analyse moon flybys", primary=True)
        self.inspect.clicked.connect(self.analyse)
        self.form.addWidget(self.inspect)
        self.form.addWidget(self.b_design)
        self.form.addWidget(self.b_atlas)
        self.b_model = _button("Get ESA's detailed model")
        self.b_model.clicked.connect(self.get_model)
        self.form.addWidget(self.b_model)
        self.finish()

        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(6, 6, 6, 0)
        v.setSpacing(4)
        top = QtWidgets.QHBoxLayout()
        self.head = QtWidgets.QLabel()
        self.head.setObjectName("h2")
        self.phases = QtWidgets.QComboBox()
        self.phases.setMinimumWidth(230)
        self.phases.currentIndexChanged.connect(self._phase_changed)
        top.addWidget(self.head, 1)
        top.addWidget(self.phases)
        self.studio = QtWidgets.QWidget()
        studio = QtWidgets.QHBoxLayout(self.studio)
        studio.setContentsMargins(0,0,0,0)
        self.spin = QtWidgets.QCheckBox("Rotate")
        self.spin.setChecked(True)
        self.focus = _button("Spacecraft")
        self.focus.setCheckable(True)
        self.focus.toggled.connect(self.focus_model)
        self.light = QtWidgets.QComboBox()
        self.light.addItems(["Studio","Sunlight","Rim light"])
        self.light.currentIndexChanged.connect(self.illuminate)
        reset = _button("Reset view")
        reset.clicked.connect(self._show_model)
        photo = _button("Save PNG…")
        photo.clicked.connect(self.capture)
        for w in (self.focus,self.spin,self.light,reset,photo):
            studio.addWidget(w)
        v.addLayout(top)
        v.addWidget(self.studio,0,QtCore.Qt.AlignRight)
        self.text = QtWidgets.QLabel()
        self.text.setWordWrap(True)
        v.addWidget(self.text)
        self.views = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.traj = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.anim = Animation()
        self.events = Table(["Date (UTC)", "Body", "Altitude [km]", "Speed [km/s]", "Event"])
        self.events.cellClicked.connect(self._to_event)
        self.traj.addWidget(self.anim)
        self.traj.addWidget(self.events)
        self.traj.setSizes([560, 150])
        self.scene = Scene3D()
        self.scene.setMinimumSize(260, 220)
        self.specs = QtWidgets.QLabel()
        self.specs.setWordWrap(True)
        self.specs.setOpenExternalLinks(True)
        self.specs.setAlignment(QtCore.Qt.AlignTop)
        self.specs.setTextInteractionFlags(QtCore.Qt.TextBrowserInteraction)
        self.specs.setContentsMargins(10, 6, 6, 6)
        self.specs_box = QtWidgets.QScrollArea()
        self.specs_box.setWidgetResizable(True)
        self.specs_box.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.specs_box.setWidget(self.specs)
        self.craft = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.craft.addWidget(self.scene)
        self.craft.addWidget(self.specs_box)
        self.craft.setSizes([420, 230])
        self.views.addWidget(self.traj)
        self.views.addWidget(self.craft)
        self.views.setSizes([600, 440])
        v.addWidget(self.views, 1)
        self.tabs.addTab(box, "Mission")
        self.tabs.tabBar().hide()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._turn)
        self._fill()
        self.show_mission("voyager2")

    # ---- the list
    @staticmethod
    def _words(k):
        """The text that the search looks at."""
        from ..atlas_data import ATLAS_BY_KEY
        s = SPACECRAFT[k]
        bodies = [b for b in (load_mission_kernel(k).visits if has_mission_kernel(k) else (s[5],)) if b]
        return " ".join((s[0], s[1], *(ATLAS_BY_KEY[b].name if b in ATLAS_BY_KEY else b for b in bodies))).lower()

    def _fill(self, *_):
        q = self.search.text().strip().lower()
        self.list.blockSignals(True)
        self.list.clear()
        for name, keys in GROUPS:
            keys = [k for k in keys if q in self._words(k)]
            if not keys:
                continue
            h = QtWidgets.QListWidgetItem(name)
            h.setFlags(QtCore.Qt.NoItemFlags)
            f = h.font()
            f.setBold(True)
            h.setFont(f)
            self.list.addItem(h)
            for k in keys:
                it = QtWidgets.QListWidgetItem("   " + SPACECRAFT[k][0])
                it.setData(QtCore.Qt.UserRole, k)
                self.list.addItem(it)
                if k == self._key:
                    self.list.setCurrentItem(it)
        self.list.blockSignals(False)

    def keys(self):
        """The missions in the list now."""
        return [k for k in (self.list.item(i).data(QtCore.Qt.UserRole) for i in range(self.list.count())) if k]

    def show_body(self, body):
        """The missions that went to one body of the atlas (called from there)."""
        from ..atlas_data import ATLAS_BY_KEY
        self.search.setText(ATLAS_BY_KEY[body].name)
        here = at_body(body)
        if here:
            self.show_mission(here[0], body)

    def _picked(self, it, _old=None):
        if it is not None and it.data(QtCore.Qt.UserRole):
            self.show_mission(it.data(QtCore.Qt.UserRole))

    # ---- one mission
    def selection(self):
        return dict(mission=self.key(), phase=self.phases.currentIndex())

    def restore_selection(self, value):
        if value.get("mission") in SPACECRAFT:
            self.show_mission(value["mission"])
            if 0 <= int(value.get("phase", 0)) < self.phases.count():
                self.phases.setCurrentIndex(int(value["phase"]))

    def key(self):
        return self._key

    def show_mission(self, key, body=None):
        if key not in SPACECRAFT:
            raise KeyError(key)
        self.focus.setChecked(False)
        self._key = key
        from ..encounters import MISSIONS
        self.inspect.setVisible(key in MISSIONS)
        for i in range(self.list.count()):
            if self.list.item(i).data(QtCore.Qt.UserRole) == key and self.list.currentRow() != i:
                self.list.blockSignals(True)
                self.list.setCurrentRow(i)
                self.list.blockSignals(False)
        name, home = SPACECRAFT[key][0], SPACECRAFT[key][5]
        self.bundle = load_mission_kernel(key) if has_mission_kernel(key) else None
        src = model_source(key)
        sources = [f"Trajectory: {html.escape(self.bundle.source)}" if self.bundle else "", f"Model: {src}" if src else ""]
        self.head.setText(name)
        self.specs.setText(specs_html(key))
        self.text.setText(NOTES[key])
        self._model_source = sources[1]
        self.note(". ".join(q for q in sources if q))
        self.body = (self.bundle.visits[0] if self.bundle and self.bundle.visits else home) or "earth"
        self._label_buttons(key)

        self._offer_model()
        self.traj.setVisible(self.bundle is not None)
        self.studio.setVisible(bool(src))
        self.scene.setVisible(bool(src))
        self.craft.setVisible(bool(src) or MODEL_OF.get(key, key) in _specs())
        self.phases.blockSignals(True)
        self.phases.clear()
        if self.bundle:
            ph = self.bundle.phases
            for p in ph:
                self.phases.addItem(p.title)
            here = [i for i, p in enumerate(ph) if body in (p.central_body, *p.bodies_r_km)]
            self.phases.setCurrentIndex(next((i for i in here if ph[i].central_body != "sun"), here[0] if here else 0))
        self.phases.blockSignals(False)
        self.phases.setVisible(self.phases.count() > 1)
        if self.bundle:
            self._phase_changed()
        if src:
            self._show_model()

    def analyse(self):
        page = self.win.page["MoonToursPage"]
        row = self.events.currentRow() if self.phase.central_body in ("saturn", "jupiter") else -1
        page.encounters.load_mission(self._key, row if row>=0 else None)
        self.win.show_page(page)
        page.tabs.setCurrentWidget(page.encounters)

    def focus_model(self,on):
        self.traj.setVisible(not on and self.bundle is not None)
        self.specs_box.setVisible(not on)
        self.focus.setText("Show trajectory" if on else "Spacecraft")

    def capture(self):
        path,_ = QtWidgets.QFileDialog.getSaveFileName(self,"Save spacecraft",self._key+".png","PNG (*.png)")
        if path and not self.scene.grabFramebuffer().save(path,"PNG"):
            self.note("Could not save the image.")

    def illuminate(self,*_):
        if self._model is not None:
            self._model.lighting = self.light.currentIndex()
            self._model.update()

    def _label_buttons(self, key):
        from .. import route
        from ..atlas_data import ATLAS_BY_KEY
        name = ATLAS_BY_KEY[self.body].name.split(" (")[0].split(" / ")[0]
        r = None if key in LAGRANGE else route.to_body(self.body)
        self.b_design.setVisible(r is None or r.page is not None)
        self.b_design.setText("Compute orbits like this" if key in LAGRANGE else "Design an Earth orbit" if self.body == "earth" else f"Design a mission to {name}")
        self.b_atlas.setText(f"{name} in the atlas")

    def design(self):
        if self._key in LAGRANGE:
            sysm, point, kind = LAGRANGE[self._key]
            p = self.win.page["CR3BPPage"]
            for box, value in ((p.system, sysm), (p.point, point), (p.kind, kind)):
                i = box.findData(value)
                box.setCurrentIndex(i if i >= 0 else box.findText(value))
            self.win.show_page(p)
            p.compute_family()
            return
        a = self.win.page["SolarSystemAtlasPage"]
        a.select_body(self.body)
        a.open_in_designer()

    def atlas(self):
        a = self.win.page["SolarSystemAtlasPage"]
        self.win.show_page(a)
        a.select_body(self.body)

    def showEvent(self, e):
        super().showEvent(e)
        self.timer.start()

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)

    # ---- trajectory
    def _phase_changed(self, *_):
        i = self.phases.currentIndex()
        if self.bundle is None or not 0 <= i < len(self.bundle.phases):
            return
        p = self.phase = self.bundle.phases[i]
        known = predicted_from(self._key)
        word = "planned" if self._key in PLANNED else "predicted"
        ahead = p.ets > known
        parts = [f"Trajectory: {html.escape(_plain_source(p.source or self.bundle.source))}"
                 + (f", {word} after {et_to_utc_str(known)[:10]}" if ahead.any() and not ahead.all() and word not in self.bundle.source else ""), self._model_source]
        self.note(". ".join(q for q in parts if q))
        self.events.fill([[e.get("utc", ""), str(e.get("body", "")), f"{e['alt_km']:,.0f}" if "alt_km" in e else "",
                           f"{e.get('v_rel_km_s', 0.0):.2f}", str(e.get("note", ""))] for e in p.events])
        self.events.setVisible(bool(p.events))
        impact = p.is_impact_view
        t = (p.ets - p.ets[0]) / 86400.0
        r = np.asarray(p.sc_r_km, float)
        # the points are denser where the path bends: compare distances at equal steps of time
        ext_km = p.extent_km or float(np.percentile(np.interp(np.linspace(0, t[-1], 4000), t, np.linalg.norm(r, axis=1)), 97))
        # the bright part behind the spacecraft: all, or the last revolutions when there are many
        v = np.asarray(p.sc_v_km_s, float)
        n = np.linalg.norm(v, axis=1)
        turned = np.r_[0.0, np.cumsum(np.arccos(np.clip(np.einsum("ij,ij->i", v[1:], v[:-1]) / np.maximum(n[1:] * n[:-1], 1e-30), -1, 1)))]
        revs = turned[-1] / (2 * np.pi)
        many = revs > 60 and not p.burn_markers
        k = 1.0 / ext_km
        cb = p.central_body
        rot = "rotating" in p.frame_label
        size = 0.035 if cb == "sun" else RADIUS[cb] * k if impact or p.title.startswith("Flyby") else max(RADIUS.get(cb, 0.0) * k, 0.02)
        tour = cb in ("jupiter", "saturn") and t[-1] > 60
        burns = np.array([b["r"] for b in p.burn_markers], float).reshape(-1, 3) * k

        marks = [e for e in p.events if ("alt_km" in e or "flyby" in str(e.get("note", ""))) and str(e["body"]).lower() not in ("titan", "triton")]
        marks = marks if len(marks) <= 8 else []

        def static(s):
            it = s.body(cb, (0, 0, 0), size, color=COLORS.get(cb, (178, 168, 155)))
            s.label((0, 0, size * (1.15 if impact else 1.5) + 0.02), cb.title(), (226, 232, 240))
            for n, a in p.bodies_r_km.items():
                a = np.asarray(a, float) * k
                if rot and n == "moon":
                    continue
                if tour:                                     # one revolution is enough
                    ang = np.unwrap(np.arctan2(a[:, 1], a[:, 0]))
                    a = a[: int(np.argmax(np.abs(ang - ang[0]) > 2 * np.pi)) + 1 or None]
                if not impact:
                    s.line(a, COLORS.get(n, (180, 190, 205)), 1.2, 0.45)
            if len(burns):
                s.points(burns, (245, 248, 252), 6)
            if cb == "sun":                                  # where the path has a corner, and when
                for e in marks:
                    j = int(np.argmin(np.abs(p.ets - float(e["et"]))))
                    s.points(r[j] * k, (255, 200, 90), 6)
                    s.label(r[j] * k, f"{e['body']} {str(e.get('utc', ''))[:4]}", (255, 214, 140), 9)
            for n, a in p.extra_curves_km.items():
                a = np.asarray(a, float) * k
                s.line(a, (244, 160, 200), 1.6, 0.8)
                s.label(a[len(a) // 3], n, (244, 180, 210), 10)
            alpha = 0.12 if many else 0.30 if tour else 0.5
            cut = int(np.searchsorted(p.ets, known))
            if cut > 1:
                s.line(r[:cut] * k, (120, 170, 235), 1.2, alpha)
            if cut < len(r) - 1:                             # not flown yet, or not measured
                s.line(r[max(cut - 1, 0):] * k, (225, 175, 110), 1.2, alpha)
            return it

        def info(i):
            d = float(np.linalg.norm(r[i]))
            dist = f"{d / AU:.3f} au" if cb == "sun" else f"{d:,.0f} km" if d >= 100 else f"{d:.2f} km"
            v = float(np.linalg.norm(p.sc_v_km_s[i]))
            sp = f"{v:.2f} km/s" if v >= 0.1 else f"{v * 1e5:.1f} cm/s" if v < 0.001 else f"{v * 1e3:.1f} m/s"
            if impact:
                m = 1e3 * float(np.linalg.norm(r[i] - p.bodies_r_km["dimorphos"][i]))
                return f"{t_left[i]:.2f} s to the impact\n{m:,.0f} m from Dimorphos\n{sp}"
            return f"{dist} from {'the Sun' if cb == 'sun' else 'the Moon' if cb == 'moon' else cb.title()}\n{sp}" + (f"\n{word}" if ahead[i] else "")

        t_left = p.ets[-1] - p.ets
        bodies = [dict(name=n.title(), pos=np.asarray(a, float) * k, color=COLORS.get(n, (220, 225, 235)), size=8,
                       **(dict(sphere=RADIUS[n] * k, body=n, label_offset=1.6 * RADIUS[n] * k) if impact else {}))
                  for n, a in p.bodies_r_km.items()]
        frame = None                                         # what the camera takes in: the path, or in a flyby the part among the moons
        if not impact and not many:
            frame = np.vstack([r[:: max(1, len(r) // 3000)] * k, np.zeros((1, 3))])
            if p.title.startswith("Flyby") and p.bodies_r_km:
                near = 1.8 * max(np.linalg.norm(a, axis=1).max() for a in p.bodies_r_km.values()) * k
                frame = frame[np.linalg.norm(frame, axis=1) < near]
        rate = len(t) / 15.0 if impact else float(t[-1]) / (min(20.0 + 0.5 * revs, 240.0) if many else 90.0 if tour else 25.0)
        self.anim.load(t, r * k, bodies, static=static, extent=1.15, info=info, start=0, fit=frame,
                       fmt_time=lambda d, t0=float(p.ets[0]): et_to_utc_str(t0 + d * 86400.0, seconds=impact),
                       speeds=(("slow", rate / 4), ("normal", rate), ("fast", rate * 4)), speed_index=1, grid=False,
                       trail=3.0 * float(t[-1]) / revs if many else None, by_frame=impact)
        self.anim.set_frame(0 if impact else len(t) - 1 if not tour else len(t) // 20)
        plain = p.frame_label in p.summary                   # only the dates and the frame; anything longer stands above the picture
        self.text.setText(NOTES[self._key] + ("" if plain else " " + p.summary))
        self.anim.scene.set_hud(p.summary if plain else f"{et_to_utc_str(p.ets[0])[:10]} to {et_to_utc_str(p.ets[-1])[:10]}. {p.frame_label}")

    def _to_event(self, row, _c):
        if self.phase and 0 <= row < len(self.phase.events):
            self.anim.stop()
            self.anim.set_frame(int(np.argmin(np.abs(self.phase.ets - float(self.phase.events[row]["et"])))))

    # ---- model
    def _offer_model(self):
        """The button that gets the model from ESA, when ESA has one and it is not on this computer."""
        from .. import esa_models as E
        k = self._key
        self.b_model.setVisible(k in E.MODELS and not E.path(k).is_file())
        if k in E.MODELS:
            self.b_model.setText(f"Get ESA's detailed model ({E.MODELS[k][3]} MB)")
            self.b_model.setToolTip("Downloads it from ESA's SciFleet (scifleet.esa.int) to this computer. ESA lets everybody download its models but "
                                    "does not let others pass them on, so they are not part of Halo.")

    def get_model(self):
        from .. import esa_models as E
        from .nasa_meshes import clear_mesh_cache
        k = self._key
        dlg = QtWidgets.QProgressDialog("Connecting to ESA…", "Cancel", 0, 100, self)
        dlg.setWindowTitle(f"Model of {SPACECRAFT[k][0]}")
        dlg.setWindowModality(QtCore.Qt.WindowModal)
        dlg.setMinimumDuration(0)

        def progress(name, done, total):
            dlg.setLabelText(f"{name}, {done / 1e6:.0f} of {total / 1e6:.0f} MB" + ("\nConverting…" if done == total else ""))
            dlg.setValue(min(99, int(100 * done / total)) if total else 0)
            QtWidgets.QApplication.processEvents()
            return not dlg.wasCanceled()
        try:
            done = E.fetch(k, progress)
        except Exception as exc:  # noqa: BLE001
            dlg.close()
            QtWidgets.QMessageBox.warning(self, "Model", f"The download did not work: {exc}")
            return
        dlg.close()
        if done:
            clear_mesh_cache()
            self.show_mission(k)

    def _show_model(self):
        from .spacecraft_models import GLSpacecraftModelItem, view_of
        k = MODEL_OF.get(self._key, self._key)
        dist, elev, az = view_of(k)
        self.scene.begin(extent=5.5, grid=False, stars=True)
        self.scene.setCameraPosition(distance=dist, elevation=elev, azimuth=az)
        self._model = GLSpacecraftModelItem(k, spin_deg=self._spin)
        self.scene.addItem(self._model)
        self.illuminate()

    def _turn(self):
        if self._model is not None and self.scene.isVisible() and self.spin.isChecked():
            self._spin = (self._spin + 0.5) % 360.0
            self._model.set_pose(spin_deg=self._spin)
