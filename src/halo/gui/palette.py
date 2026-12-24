"""Go to a page, preset, input or action by typing (⌘K)."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class CommandPalette(QtWidgets.QDialog):
    """⌘K: type to jump to a page, a body or a mission, or run an action. Entries are (text, callable) or
    (text, callable, more words); every word typed must appear in the text or among the other words."""

    def __init__(self, win, entries):
        super().__init__(win)
        self.setWindowTitle("Go to…")
        self.setModal(True)
        self.resize(560, 420)
        self.entries = [(e[0], e[1], f"{e[0]} {e[2] if len(e) > 2 else ''}".lower()) for e in entries]
        lay = QtWidgets.QVBoxLayout(self)
        self.edit = QtWidgets.QLineEdit()
        self.edit.setPlaceholderText("Page, body, mission, preset or action (e.g. 'halo', 'europa', 'save')")
        self.list = QtWidgets.QListWidget()
        lay.addWidget(self.edit)
        lay.addWidget(self.list, 1)
        self.edit.textChanged.connect(self.refilter)
        self.edit.returnPressed.connect(self.accept_current)
        self.list.itemActivated.connect(lambda *_: self.accept_current())
        self.edit.installEventFilter(self)
        self.refilter("")

    def matches(self, text):
        words = text.lower().split()
        return [(t, f) for t, f, where in self.entries if all(w in where for w in words)]

    def refilter(self, text):
        self.list.clear()
        self._shown = self.matches(text)
        for t, _ in self._shown:
            self.list.addItem(t)
        if self._shown:
            self.list.setCurrentRow(0)

    def eventFilter(self, obj, ev):
        if obj is self.edit and ev.type() == QtCore.QEvent.KeyPress and ev.key() in (QtCore.Qt.Key_Down,
                                                                                       QtCore.Qt.Key_Up):
            k = self.list.currentRow() + (1 if ev.key() == QtCore.Qt.Key_Down else -1)
            self.list.setCurrentRow(max(0, min(self.list.count() - 1, k)))
            return True
        return super().eventFilter(obj, ev)

    def accept_current(self):
        k = self.list.currentRow()
        if 0 <= k < len(self._shown):
            self.accept()
            self._shown[k][1]()
