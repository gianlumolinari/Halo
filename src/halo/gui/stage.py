"""The layout of a page: the view fills the window, the inputs and the results are cards over it.

Over a 3D view the cards float and the scene is centred in the free part. Beside a plot the inputs keep their own column,
so that nothing is covered. Pages with FLOATING = False (the worked mathematics) have the inputs in a fixed column.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .theme import KpiStrip

GAP = 12
Ev = QtCore.QEvent


class FactsCard(QtWidgets.QFrame):
    """The results of a KpiStrip as rows: name on the left, value on the right."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("glass")
        self.grid = QtWidgets.QGridLayout(self)
        self.grid.setContentsMargins(14, 10, 14, 10)
        self.grid.setHorizontalSpacing(16)
        self.grid.setVerticalSpacing(5)
        self.rows = []

    def set_rows(self, rows):
        rows = [(str(a), str(b)) for a, b in rows if str(b).strip() not in ("", "—")]
        if rows == self.rows:
            return
        if [a for a, _ in rows] == [a for a, _ in self.rows]:                  # the same names: only the values change
            for i, (_, b) in enumerate(rows):
                self.grid.itemAtPosition(i, 1).widget().setText(b)
            self.rows = rows
            if self.sizeHint().width() > self.width():
                self.parent()._soon.start()
            return
        self.rows = rows
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        for i, (a, b) in enumerate(rows):
            for j, (text, name) in enumerate(((a, "fact_name"), (b, "fact_value"))):
                lab = QtWidgets.QLabel(text)
                lab.setObjectName(name)
                if j:
                    lab.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                    lab.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                self.grid.addWidget(lab, i, j)
                lab.show()                                     # the layout counts only visible labels, and the card is measured at once


class Stage(QtWidgets.QWidget):
    """Holds the view (`right`) and the card with the inputs (`card`) of a page."""

    def __init__(self, page, right, card, width):
        super().__init__()
        self.page, self.right, self.card, self.card_width = page, right, card, width
        right.setParent(self)
        card.setParent(self)
        self.facts = FactsCard(self)
        self.facts.hide()
        self._busy = False
        self._pad = None
        self._soon = QtCore.QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.setInterval(0)
        self._soon.timeout.connect(self.arrange)
        self.setMinimumSize(560, 320)
        card.installEventFilter(self)
        card.widget().installEventFilter(self)
        page.tabs.currentChanged.connect(lambda *_: self._soon.start())

    def minimumSizeHint(self):
        return QtCore.QSize(560, 320)

    def eventFilter(self, w, e):
        if e.type() in (Ev.LayoutRequest, Ev.ShowToParent, Ev.HideToParent) and not self._busy:
            self._soon.start()
        return False

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.arrange()

    def showEvent(self, e):
        super().showEvent(e)
        self._soon.start()

    # ---- what is on the page
    def scenes(self):
        """The 3D scenes that fill the shown tab, or nothing when it is a plot."""
        from .views import Animation, OrbitPlayer, Scene3D
        w = self.page.tabs.shown()
        if not getattr(self.page, "FLOATING", True):
            return []
        if isinstance(w, Scene3D):
            return [w]
        if isinstance(w, Animation) or (isinstance(w, OrbitPlayer) and not w.two_views()):
            return [w.scene if isinstance(w, Animation) else w.main_view()]
        more = getattr(w, "stage_scene", None)
        return [more] if more is not None else []

    def strip(self):
        """The row of result tiles above the tabs, and its box in the splitter."""
        for i in range(self.right.count()):
            box = self.right.widget(i)
            if box is self.page.tabs:
                break
            k = box if isinstance(box, KpiStrip) else box.findChild(KpiStrip)
            if k is not None:
                return k, box
        return None, None

    def rows(self):
        own = self.page.result_rows()
        if own is not None:
            return own
        k, _ = self.strip()
        return [] if k is None else k.metrics()

    # ---- places
    def arrange(self):
        if self._busy or self.width() < 50:
            return
        self._busy = True
        try:
            self._arrange()
        finally:
            self._busy = False

    def _arrange(self):
        W, H = self.width(), self.height()
        inputs = not self.card.isHidden()
        w = max(self.card.minimumWidth(), min(self.card_width, max(270, W // 3))) if inputs else 0
        floating = getattr(self.page, "FLOATING", True)
        self.card.setProperty("floating", floating)
        if not floating:
            self.card.setGeometry(0, 0, w, H)
            self.right.setGeometry(w, 0, W - w, H)
            self.facts.hide()
            return
        k, box = self.strip()
        if box is not None:
            box.hide()
            if not k.property("staged"):
                k.setProperty("staged", True)
                k.changed.connect(self._soon.start)
        shown = self.page.tabs.shown()
        if hasattr(shown, "show_ine") and not shown.property("staged"):
            shown.setProperty("staged", True)
            shown.show_ine.toggled.connect(lambda *_: self._soon.start())
        self.right.setGeometry(0, 0, W, H)
        scenes = self.scenes()
        left = w + 2 * GAP if inputs else 0
        self._set_pad(0 if scenes else left)
        tabs = self.page.tabs
        bar = tabs.tabBar()
        top = tabs.mapTo(self, QtCore.QPoint(0, 0)).y() + (bar.height() if not bar.isHidden() and tabs.count() > 1 else 0) + GAP
        for i in range(self.right.indexOf(tabs) + 1, self.right.count()):                       # tables below the view
            m = self.right.widget(i).layout().contentsMargins()
            self.right.widget(i).layout().setContentsMargins(left + (6 if left else 6), m.top(), 6, m.bottom())
        rows = self.rows()
        self.facts.set_rows(rows)
        self.facts.setVisible(bool(self.facts.rows))
        self.facts.setMinimumWidth(0)
        self.facts.adjustSize()
        room = H - top - GAP
        fh = self.facts.sizeHint().height() if self.facts.rows else 0
        fw = 0
        if self.facts.rows and (scenes or not inputs):
            fw = max(210, self.facts.sizeHint().width())
            self.facts.setGeometry(W - fw - GAP, top, fw, fh)
            fh = self.facts.height()
        elif self.facts.rows:
            room = max(room - fh - GAP, 160)
        if inputs:
            need = self.card.widget().sizeHint().height() + 2 * self.card.frameWidth() + 6
            h = room if self._stretches() else min(need, room)
            self.card.setGeometry(GAP, top, w, h)
            self.card.raise_()
            if self.facts.rows and not fw:
                self.facts.setGeometry(GAP, top + h + GAP, w, fh)
        self.facts.raise_()
        for s in scenes:
            # the scene goes beside the results, or in a narrow window under them, where more room is left
            beside = (W - left - fw - GAP, s.height())
            low = top + fh + GAP - s.mapTo(self, QtCore.QPoint(0, 0)).y()
            under = (W - left, s.height() - low)
            if fw and min(under) > 1.25 * min(beside):
                s.set_insets(left, low, 0)
            else:
                s.set_insets(left, 0, fw + GAP if fw else 0)
        shown = tabs.shown()
        for place in ("_place_overlay", "_place"):                                               # the time bar of a player
            if hasattr(shown, place) and hasattr(shown, "time_bar"):
                getattr(shown, place)()

    def _stretches(self):
        """True when something in the inputs should grow with the window (a list, a text with results)."""
        f = self.page.form
        for i in range(f.count()):
            w = f.itemAt(i).widget()
            if f.stretch(i) and w is not None and not w.isHidden():
                return True
        return False

    def _set_pad(self, left):
        if left != self._pad:
            self._pad = left
            self.page.tabs.setObjectName("stage_tabs")
            self.page.tabs.setStyleSheet(f"QTabWidget#stage_tabs::pane {{ border: none; padding-left: {left}px; }}")


class TimeBar(QtWidgets.QFrame):
    """One row of controls for everything that moves, over the lower edge of the view; the rest is behind View."""

    def __init__(self, parent, row, extra):
        super().__init__(parent)
        self.setObjectName("glass")
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(12, 6, 12, 6)
        h.setSpacing(8)
        for w, stretch in row:
            if isinstance(w, QtWidgets.QSlider):
                w.setMinimumWidth(110)
            h.addWidget(w, stretch)
        self._always = bool(extra)
        self.more = QtWidgets.QFrame(parent)
        self.more.setObjectName("glass")
        m = QtWidgets.QHBoxLayout(self.more)
        m.setContentsMargins(12, 6, 12, 6)
        m.setSpacing(8)
        for w in extra:
            m.addWidget(w)
        self.more.hide()
        self.b_more = QtWidgets.QPushButton("View")
        self.b_more.setCheckable(True)
        self.b_more.setToolTip("What the camera follows, and saving the animation")
        self.b_more.toggled.connect(self._open)
        h.addWidget(self.b_more)

    def _open(self, on):
        self.more.setVisible(on)
        self.place(*self._area)

    _area = (0, 0, 0, 0)

    def place(self, left, right, W, H):
        """Between two insets of a view of W by H; returns the height that is taken at the lower edge."""
        self._area = (left, right, W, H)
        if self.isHidden():
            self.more.hide()
            return 0
        room = max(W - left - right - 2 * GAP, 200)
        self._fit(room)
        w = min(room, max(self.minimumSizeHint().width(), 760))
        h = self.sizeHint().height()
        x = left + (W - left - right - w) // 2
        self.setGeometry(max(x, 4), H - h - GAP, w, h)
        self.raise_()
        if not self.more.isHidden():
            q = self.more.sizeHint()
            self.more.setGeometry(max(x + w - q.width(), 4), H - h - 2 * GAP - q.height() + 4, q.width(), q.height())
            self.more.raise_()
        return h + 2 * GAP

    def _fit(self, room):
        """Choices that do not fit in the row go behind View, from the last one; they come back when there is room."""
        h, m = self.layout(), self.more.layout()
        choice = (QtWidgets.QComboBox, QtWidgets.QCheckBox)
        wide = lambda w: max(w.sizeHint().width(), w.minimumWidth()) + h.spacing()  # noqa: E731
        inside = [h.itemAt(i).widget() for i in range(h.count())]
        need = 24 + sum(wide(w) for w in inside if w is not None and w is not self.b_more and not w.isHidden())
        need += wide(self.b_more)
        moved = self.__dict__.setdefault("_moved", [])
        while need > room:
            q = [w for w in inside if isinstance(w, choice) and not w.isHidden()]
            if not q:
                break
            w = q[-1]
            inside.remove(w)
            need -= wide(w)
            moved.append((w, h.indexOf(w), h.stretch(h.indexOf(w))))
            m.insertWidget(0, w)
        while moved and need + wide(moved[-1][0]) <= room:
            w, i, stretch = moved.pop()
            need += wide(w)
            h.insertWidget(i, w, stretch)
        self.b_more.setVisible(self._always or bool(moved))
        if self.b_more.isHidden():
            self.b_more.setChecked(False)


class SceneWithBar(QtWidgets.QWidget):
    """A 3D scene that fills the tab, with one row of controls over its lower edge."""

    def __init__(self, scene, row, extra=()):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.stage_scene = self.scene = scene
        v.addWidget(scene)
        self.time_bar = TimeBar(self, row, list(extra))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_overlay()

    def _place_overlay(self):
        le, _, ri, _ = self.scene.insets
        self.scene.set_insets(bottom=self.time_bar.place(le, ri, self.width(), self.height()))
