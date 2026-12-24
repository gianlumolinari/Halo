"""The Checks window: a page's results next to the published numbers.

The values are computed when the window opens, in the worker process, by
`halo.checks`; nothing shown here is stored.
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ..checks import CHECKS as ALL
from ..checks import for_page
from .tex import MathLabel

CHECKS = {c.page for c in ALL.values()}


def new_table():
    """Empty table for `fill_rows`."""
    t = QtWidgets.QTableWidget(0, 6)
    t.setHorizontalHeaderLabels(["Quantity", "Published", "Halo", "Difference", "Allowed", "Unit"])
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.verticalHeader().hide()
    t.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
    for c in range(1, 6):
        t.horizontalHeader().setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
    return t


def fill_rows(table, rows):
    """Show compared values (dicts of halo.checks.Row); returns one line about them."""
    table.setRowCount(len(rows))
    for i, q in enumerate(rows):
        d = q["digits"]
        diff = q["halo"] - q["published"]
        for j, t in enumerate((q["quantity"], f"{q['published']:.{d}f}", f"{q['halo']:.{d + 1}f}", f"{diff:+.1e}", "" if q["tol"] is None else f"{q['tol']:.1e}", q["unit"])):
            it = QtWidgets.QTableWidgetItem(t)
            if j:
                it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            if j == 3 and q["tol"] is not None and abs(diff) > q["tol"]:
                it.setForeground(QtGui.QColor("#f0a040"))
            table.setItem(i, j, it)
    out = sum(q["tol"] is not None and abs(q["halo"] - q["published"]) > q["tol"] for q in rows)
    notes = "; ".join(dict.fromkeys(q["note"] for q in rows if q["note"]))
    return (f"{out} of {len(rows)} values differ by more than allowed. " if out else
            f"Computed now: {len(rows)} values, all within the allowed difference. ") + notes


class ChecksDialog(QtWidgets.QDialog):
    def __init__(self, win, page=None):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Halo against published numbers")
        self.resize(900, 620)
        self.items = for_page(page) if page in CHECKS else list(ALL.values())
        v = QtWidgets.QVBoxLayout(self)
        self.pick = QtWidgets.QComboBox()
        for c in self.items:
            self.pick.addItem(c.title, c.key)
        self.pick.currentIndexChanged.connect(self.compute)
        v.addWidget(self.pick)
        self.text = MathLabel()
        v.addWidget(self.text)
        self.table = new_table()
        v.addWidget(self.table, 1)
        self.state = QtWidgets.QLabel()
        self.state.setObjectName("hint")
        self.state.setWordWrap(True)
        v.addWidget(self.state)
        self.compute()

    def compute(self, *_):
        c = ALL[self.pick.currentData()]
        self.text.set_math(f"<p>{c.source}</p><p>{c.what}</p>")
        self.table.setRowCount(0)
        self.state.setText("Computing…")
        self.win.run("published_check", self.show_rows, key=c.key)

    def show_rows(self, r):
        if r["key"] != self.pick.currentData():
            return
        self.state.setText(fill_rows(self.table, r["rows"]))


def show_checks(win, page=None):
    d = ChecksDialog(win, page)
    d.show()
    win._checks = d
    return d
