"""Start page: pick a body and design a mission to it, or open a page or an exercise."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .common import Page, _button, _group
from .theme import FlowLayout

GALLERY = Path(__file__).resolve().parent.parent / "data" / "gallery"
# picture, title, one line, page
CARDS = [                                                  # in the order of the list on the left
    ("gallery_atlas.jpg", "Solar System atlas", "Planets, moons, asteroids and comets in 3D", "SolarSystemAtlasPage"),
    ("gallery_missions.jpg", "Missions", "Cassini, Rosetta, Webb: trajectory and spacecraft in 3D", "MissionsPage"),
    ("gallery_own.jpg", "Your own trajectory", "A file from any program, in any frame, against Halo's models", "OwnTrajectoryPage"),
    ("gallery_orbit.jpg", "Orbit basics", "Elements, ground track, drift, eclipses and manoeuvres", "OrbitBasicsPage"),
    ("gallery_transfer.jpg", "Interplanetary", "Launch dates, Lambert arcs and planetary flybys", "TransferPage"),
    ("gallery_moontours.jpg", "Moon tours", "Tisserand graph, flybys, leveraging and endgame", "MoonToursPage"),
    ("gallery_orbits.jpg", "Periodic orbits", "Lyapunov, halo, retrograde and rarer families", "CR3BPPage"),
    ("gallery_poincare.jpg", "Poincaré map", "Order, chaos and resonant orbits at one energy", "PoincarePage"),
    ("gallery_manifolds.jpg", "Manifolds and connections", "Invariant manifold tubes, Poincaré sections and heteroclinic connections", "ConnectionsPage"),
    ("gallery_reach.jpg", "Reaching an orbit", "From a parking orbit to a halo orbit or the Gateway's", "OrbitTransferPage"),
    ("gallery_cyclers.jpg", "Cyclers", "Orbits that return to both bodies again and again", "CyclersPage"),
    ("gallery_rockets.jpg", "Rockets", "Which one can launch it, and at what time of day", "LaunchVehiclePage"),
    ("gallery_frames.jpg", "Frames and rotations", "Direction cosine matrices, one turn of the axes at a time", "FramesPage"),
    ("gallery_correction.jpg", "Differential correction", "Newton's method on a periodic orbit, matrix by matrix", "CorrectionPage"),
    ("gallery_build.jpg", "Building a manifold", "From a periodic orbit to its tube in seven steps", "ManifoldStepsPage"),
    ("gallery_burn.jpg", "Optimising a manoeuvre", "Minimisation of the Δv of a manoeuvre", "BurnSearchPage"),
    ("gallery_papers.jpg", "Reproduce a paper", "Background, equations, and the printed numbers next to Halo's", "PapersPage"),
]
# shown first in the "Design a mission to" box: name, atlas key
SUGGESTED = [("Mars", "mars"), ("Europa", "europa"), ("Bennu", "bennu"), ("Halley's comet", "halley"), ("3I/ATLAS", "3i_atlas"),
             ("Titan", "titan"), ("The Moon", "moon")]


class WelcomePage(Page):
    FLOATING = False
    title = "Start"
    summary = "Pick a body and design a mission to it, open a page, or follow an exercise."

    def __init__(self, win):
        super().__init__(win, controls_width=(270, 330))
        self.recent = QtWidgets.QListWidget()
        self.recent.setMaximumHeight(170)
        self.recent.itemActivated.connect(lambda it: self.win.open_session(it.data(QtCore.Qt.UserRole)))
        b_open = _button("Open a session…")
        b_open.clicked.connect(lambda: self.win.open_session())
        self.b_resume = _button("Resume where you left off")
        self.b_resume.clicked.connect(self.resume)
        self.form.addWidget(_group("Sessions", [self.b_resume, self.recent, b_open]))
        tips = QtWidgets.QLabel("<b>⌘K</b>&nbsp; find a page, a body or an input<br><b>⌘↩</b>&nbsp; run the page<br>"
                                "<b>F1</b>&nbsp; theory of the page<br><b>⇧⌘C</b>&nbsp; the page as a script")
        tips.setObjectName("hint")
        self.form.addWidget(_group("Shortcuts", [tips]))
        self.finish()

        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(26, 22, 26, 22)
        v.setSpacing(14)
        head = QtWidgets.QLabel("Design a mission")
        head.setObjectName("h1")
        v.addWidget(head)
        sub = QtWidgets.QLabel("Choose a body of the Solar System. Halo opens the page that fits it, then the rocket that can launch it.")
        sub.setObjectName("hint")
        sub.setWordWrap(True)
        v.addWidget(sub)

        row = QtWidgets.QHBoxLayout()
        self.target = QtWidgets.QComboBox()
        self.target.setEditable(True)
        self.target.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.target.setMinimumWidth(260)
        self._fill_targets()
        row.addWidget(self.target)
        self.b_design = _button("Design a mission", primary=True)
        self.b_design.clicked.connect(self.design)
        self.target.lineEdit().returnPressed.connect(self.design)
        self.b_look = _button("Look at it in the atlas")
        self.b_look.clicked.connect(self.look)
        row.addWidget(self.b_design)
        row.addWidget(self.b_look)
        row.addStretch(1)
        v.addLayout(row)

        h = QtWidgets.QLabel("Pages")
        h.setObjectName("h2")
        v.addWidget(h)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(12)
        for i, card in enumerate(CARDS):
            grid.addWidget(self._card(*card), i // 4, i % 4)
        for c in range(4):
            grid.setColumnStretch(c, 1)
        v.addLayout(grid)

        from .exercises import EXERCISES, open_exercise
        h = QtWidgets.QLabel("Exercises")
        h.setObjectName("h2")
        v.addWidget(h)
        exw = QtWidgets.QWidget()
        ex = FlowLayout(exw, hspacing=8, vspacing=8)
        for e in EXERCISES:
            b = _button(e.title)
            b.setToolTip(e.question)
            b.clicked.connect(lambda _=False, k=e.key: open_exercise(self.win, k))
            ex.addWidget(b)
        v.addWidget(exw)
        v.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setWidget(box)
        self.tabs.addTab(scroll, "Start")
        self.tabs.tabBar().hide()
        self.refresh()

    def _fill_targets(self):
        from ..atlas_data import ATLAS_BODIES
        for name, key in SUGGESTED:
            self.target.addItem(name, key)
        self.target.insertSeparator(self.target.count())
        first = {k for _n, k in SUGGESTED} | {"earth"}
        for b in sorted((b for b in ATLAS_BODIES if b.key not in first), key=lambda b: b.name.lower()):
            self.target.addItem(b.name, b.key)
        c = self.target.completer()
        c.setFilterMode(QtCore.Qt.MatchContains)
        c.setCompletionMode(QtWidgets.QCompleter.PopupCompletion)

    def _key(self):
        i = self.target.findText(self.target.currentText(), QtCore.Qt.MatchFixedString)
        if i < 0:
            i = self.target.findText(self.target.currentText(), QtCore.Qt.MatchContains)
        if i < 0:
            self.win.status.setText(f"“{self.target.currentText()}” is not in the atlas")
            return None
        return self.target.itemData(i)

    def look(self):
        k = self._key()
        if k:
            p = self.win.page["SolarSystemAtlasPage"]
            self.win.show_page(p)
            p.select_body(k)

    def design(self):
        k = self._key()
        if k:
            p = self.win.page["SolarSystemAtlasPage"]
            p.select_body(k)
            p.open_in_designer()

    def _card(self, picture, title, line, page):
        b = QtWidgets.QPushButton()
        b.setObjectName("card")
        b.setCursor(QtCore.Qt.PointingHandCursor)
        b.setMinimumHeight(190)
        v = QtWidgets.QVBoxLayout(b)
        v.setContentsMargins(8, 8, 8, 10)
        v.setSpacing(5)
        pic = QtWidgets.QLabel()
        pic.setFixedHeight(100)
        pic.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        pic.setAlignment(QtCore.Qt.AlignCenter)
        pm = QtGui.QPixmap(str(GALLERY / picture))
        if not pm.isNull():
            pic.setPixmap(pm.scaled(300, 100, QtCore.Qt.KeepAspectRatioByExpanding, QtCore.Qt.SmoothTransformation))
        t, d = QtWidgets.QLabel(title), QtWidgets.QLabel(line)
        t.setObjectName("card_title")
        d.setObjectName("hint")
        d.setWordWrap(True)
        for w in (pic, t, d):
            w.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            v.addWidget(w)
        v.addStretch(1)
        b.clicked.connect(lambda _=False: self.win.show_page(page))
        return b

    def refresh(self):
        self.recent.clear()
        for p in self.win._recent_sessions():
            it = QtWidgets.QListWidgetItem(Path(p).name)
            it.setToolTip(p)
            it.setData(QtCore.Qt.UserRole, p)
            self.recent.addItem(it)
        self.recent.setVisible(self.recent.count() > 0)
        from . import session
        self.b_resume.setEnabled(session.AUTOSAVE.is_file())

    def resume(self):
        from . import session
        if session.AUTOSAVE.is_file():
            self.win.open_session(str(session.AUTOSAVE))
