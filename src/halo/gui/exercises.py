"""Five guided exercises, opened from the Start page.

Each one sets up a page, asks one question, gives a hint, and shows the answer on the same page together with the
code that computes it. The numbers in the answers are recomputed by tests/test_exercises.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6 import QtCore, QtWidgets

from .common import _button


@dataclass(frozen=True)
class Exercise:
    key: str
    title: str
    page: str
    question: str
    setup: Callable                 # page -> inputs of the question
    hint: str
    answer: str
    solve: Callable                 # page -> inputs of the answer, computed


def _combo(box, text):
    i = box.findText(text)
    if i < 0:
        i = box.findData(text)                  # boxes that show a name and keep a key
    if i < 0:
        raise KeyError(text)
    box.setCurrentIndex(i)


def _date(edit, s):
    edit.setDate(QtCore.QDate.fromString(s, "yyyy-MM-dd"))


# ---- 1
def _sso(page, inc):
    _combo(page.body, "Earth")
    page.mode.setCurrentIndex(0)
    page.p1.setValue(600.0)
    page.p2.setValue(600.0)
    page.inc.setValue(inc)
    page.zonal.setChecked(True)
    page.tabs.show_name("J2 drift")


# ---- 2
def _mars(page, first, last, compute):
    from ..route import to_body
    page.open_target(to_body("mars"))
    _date(page.l0, first)
    _date(page.l1, last)
    page.objective.setCurrentIndex(1)
    page.bin.setValue(45.0)
    if compute:
        page.design()


# ---- 3
def _nrho(page, jacobi=None):
    _combo(page.system, "earth-moon")
    _combo(page.point, "L2")
    _combo(page.kind, "halo-S")
    page.n.setValue(150)
    if jacobi is None:
        return
    page.compute_family()

    def pick():
        page.Cj.setValue(jacobi)
        page.at_jacobi()
    page.win.when_idle(pick)


# ---- 4
def _heteroclinic(page, compute):
    page.kind.setCurrentIndex(0)
    _combo(page.system, "earth-moon")
    _combo(page.orbit, "L1 Lyapunov")
    _combo(page.orbit_b, "L2 Lyapunov")
    page.size.setValue(15.0)
    if compute:
        page.compute()


# ---- 5
def _ganymede(page, vinf, compute):
    _combo(page.planet, "Jupiter")
    _combo(page.moon, "Ganymede")
    _combo(page.method, "Resonance hopping")
    page.vinf.setValue(vinf)
    page.p_start.setValue(200.0)
    page.p_target.setValue(14.4)
    page.alt_min.setValue(100.0)
    if compute:
        page.run()


EXERCISES = [
    Exercise(
        "sso", "An orbit that follows the Sun", "OrbitBasicsPage",
        "A satellite photographs the Earth from a circular orbit 600 km high. It should pass over every place at the same "
        "local time all year. Which inclination does it need?",
        lambda p: _sso(p, 60.0),
        "The Sun moves along the sky by 360° in 365.2422 days, so the node of the orbit must drift by +0.9856° a day. "
        "Press Vary, choose the inclination, and look at the drift of the node: where does the curve cross 0.9856?",
        "i = 97.79°. The Earth's flattening turns the orbit plane at Ω̇ = −(3/2) J₂ (R/p)² n cos i. With "
        "a = 6978.1 km this is −7.274° cos i a day, and it equals +0.9856° for cos i = −0.1355. The drift is eastward only "
        "for i above 90°, so all Sun-synchronous orbits are retrograde. Further: what does an 800 km orbit need?",
        lambda p: _sso(p, 97.7877)),
    Exercise(
        "mars", "When can we leave for Mars?", "TransferPage",
        "Missions to Mars leave in groups, with about two years between one group and the next. Between 2026 and 2033, when "
        "is a launch cheapest, and what sets the time between the windows?",
        lambda p: _mars(p, "2026-06-01", "2033-09-01", False),
        "The Earth takes 365.26 days to go round the Sun, Mars 686.98. After how many days are they in the same positions "
        "relative to each other? Compare it with the minima of the curve that “Design trajectory” draws here.",
        "The best launch dates are at the start of November 2026, the end of November 2028, the end of December 2030 and in April 2033. The geometry "
        "repeats after the synodic period, 1 / (1/365.256 − 1/686.980) = 779.9 days, about 26 months. The windows are not equally "
        "good, because the orbit of Mars is eccentric (e = 0.093) and inclined by 1.85°. Further: which window needs "
        "the lowest launch energy?",
        lambda p: _mars(p, "2026-06-01", "2033-09-01", True)),
    Exercise(
        "nrho", "The Gateway orbit", "CR3BPPage",
        "The orbit that NASA chose for the Gateway station is a southern L2 halo that goes round nine times in two synodic months "
        "(29.53 days each). How close to the Moon's surface does it pass?",
        lambda p: _nrho(p),
        "In the units of the three-body problem the Moon goes round in 2π, which stands for 27.32 days. A synodic month is then "
        "2π · 29.5306 / 27.3217 = 6.791. Two of them hold nine orbits: that gives the period. Compute the family, open the tab "
        "Family, and look for the member with this period.",
        "The period is 2 · 6.791 / 9 = 1.509, at a Jacobi constant of 3.0467. The orbit passes about 1,530 km above the "
        "surface of the Moon. Its stability index is 1.3. An index of 1 means that small errors do not grow, so this orbit is almost stable and "
        "cheap to keep. Further: the family also holds orbits with index 1; how high above the Moon do they pass?",
        lambda p: _nrho(p, 3.04665)),
    Exercise(
        "heteroclinic", "From L1 to L2 without a manoeuvre", "ConnectionsPage",
        "A spacecraft is on a small Lyapunov orbit around L1 of the Earth–Moon system. Can it reach a Lyapunov orbit of the same energy "
        "around L2 without using propellant, and how long does it take?",
        lambda p: _heteroclinic(p, False),
        "It has to leave on the unstable manifold of the first orbit and arrive on the stable manifold of the second. "
        "“Find connections” cuts both tubes at the Moon's x. Where the two curves cross, position and velocity are equal.",
        "Yes. At C = 3.1454 the two curves cross at two points, so there are two heteroclinic connections, with a flight time "
        "of 35.0 days each. The manoeuvre at the crossing is zero. Most of the time is spent winding "
        "off the first orbit and onto the second. Further: what happens with a smaller orbit?",
        lambda p: _heteroclinic(p, True)),
    Exercise(
        "ganymede", "Down to Ganymede by flybys", "MoonToursPage",
        "A spacecraft arrives at Jupiter on a 200-day orbit and meets Ganymede with a v∞ of 6 km/s. How many flybys, at 100 km or "
        "higher, bring its period down to 14.4 days?",
        lambda p: _ganymede(p, 6.0, False),
        "A flyby turns the v∞ by at most δ, with sin(δ/2) = 1 / (1 + r v∞²/μ). After each flyby the period must be a multiple of "
        "Ganymede's 7.155 days, n/m, so that the two meet again.",
        "Three flybys, in 114 days. The spacecraft goes to the resonances 7:1 (50.1 days), 7:2 (25.0 days) and 2:1 (14.3 days). One flyby "
        "turns the v∞ by at most 10.5°. A slower encounter bends more: with 5 km/s the limit is 14.5° and the tour takes 86 "
        "days. Further: from which v∞ on are four flybys needed?",
        lambda p: _ganymede(p, 6.0, True)),
]


def open_exercise(win, key):
    e = next(q for q in EXERCISES if q.key == key)
    old = getattr(win, "_exercise", None)
    if old is not None:
        old.close()
    win._exercise = d = ExerciseDialog(win, e)
    d.show()
    return d


class ExerciseDialog(QtWidgets.QDialog):
    """Stays beside the page: question, hint, answer."""

    def __init__(self, win, e):
        super().__init__(win)
        self.win, self.e = win, e
        self.setWindowTitle("Exercise")
        v = QtWidgets.QVBoxLayout(self)
        v.setSizeConstraint(QtWidgets.QLayout.SetFixedSize)       # the window grows with the hint and the answer
        v.setSpacing(10)
        t = QtWidgets.QLabel(e.title)
        t.setObjectName("h2")
        v.addWidget(t)
        self.q, self.h, self.a = (self._text(s) for s in (e.question, e.hint, e.answer))
        self.b_hint, self.b_answer = _button("Hint"), _button("Show the answer")
        self.b_code = _button("The code for it")
        self.b_code.setToolTip("Python and MATLAB scripts that compute what is on the page")
        v.addWidget(self.q)
        v.addWidget(self.h)
        v.addWidget(self.a)
        row = QtWidgets.QHBoxLayout()
        for b in (self.b_hint, self.b_answer, self.b_code):
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        for w in (self.h, self.a, self.b_code):
            w.hide()
        self.b_hint.clicked.connect(self.hint)
        self.b_answer.clicked.connect(self.answer)
        self.b_code.clicked.connect(self.code)
        self.page = win.page[e.page]
        win.show_page(self.page)
        e.setup(self.page)
        g = win.geometry()
        self.adjustSize()
        self.move(g.right() - self.width() - 30, g.bottom() - self.height() - 60)

    @staticmethod
    def _text(s):
        w = QtWidgets.QLabel(s)
        w.setWordWrap(True)
        w.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        w.setFixedWidth(430)
        w.setFixedHeight(w.heightForWidth(430) + 4)
        return w

    def hint(self):
        self.h.show()
        self.b_hint.setEnabled(False)
        self.adjustSize()

    def answer(self):
        self.a.show()
        self.b_code.show()
        self.b_answer.setEnabled(False)
        self.adjustSize()
        self.win.show_page(self.page)
        self.e.solve(self.page)

    def code(self):
        self.win.show_page(self.page)
        self.win.open_code()
