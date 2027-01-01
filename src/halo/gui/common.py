"""Shared widgets and the Page base class of the desktop app."""
from __future__ import annotations


from PySide6 import QtCore, QtWidgets

from .. import workflows as S
from .stage import Stage
from .tex import LiveText
from .theme import BODY_COLORS, CollapsibleSection, EmptyState, FlowLayout, KpiStrip  # noqa: F401
from .views import Table

AU = 149597870.7
LEG_COLORS = [(255, 120, 80), (90, 200, 255), (160, 230, 90), (240, 200, 70), (220, 120, 255), (255, 160, 200)]
NAMES = {}                     # display names of small bodies by key (set on look-up)


def nm(key):
    return NAMES.get(key, key.capitalize())


def col(key):
    return BODY_COLORS.get(key, (120, 255, 170))


SYSTEMS = ["earth-moon", "sun-earth", "sun-mars", "sun-jupiter", "jupiter-europa", "saturn-titan", "sun-venus", "sun-saturn",
           "jupiter-io", "jupiter-ganymede", "jupiter-callisto", "saturn-enceladus", "neptune-triton", "pluto-charon"]


def system_label(key):
    """'jupiter-europa' -> 'Jupiter–Europa'."""
    return "–".join(w.capitalize() for w in key.split("-"))


def _date_edit(s):
    d = QtWidgets.QDateEdit(QtCore.QDate.fromString(s, "yyyy-MM-dd"))
    d.setCalendarPopup(True)
    d.setDisplayFormat("yyyy-MM-dd")
    return d


def _mjd(d: QtWidgets.QDateEdit):
    return S.date_to_mjd2000(d.date().toString("yyyy-MM-dd"))


def _spin(v, lo, hi, step=1.0, dec=2, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(v)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def _ispin(v, lo, hi, step=1):
    s = QtWidgets.QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(v)
    return s


def _esc_amp(text: str) -> str:
    """Escape literal '&' so Qt does not turn it into a mnemonic underscore."""
    import re
    return re.sub(r"(?<!&)&(?!&)", "&&", str(text))


class _Group(QtWidgets.QGroupBox):
    """The layout keeps the row heights of the width it was made with; the wrapped texts need them for the width it has."""

    def showEvent(self, e):
        super().showEvent(e)
        self.layout().invalidate()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if e.size().width() != e.oldSize().width():
            self.layout().invalidate()


def _group(title, rows):
    g = _Group(_esc_amp(title))
    f = QtWidgets.QFormLayout(g)
    f.setLabelAlignment(QtCore.Qt.AlignRight)
    f.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    for r in rows:
        if isinstance(r, tuple):
            f.addRow(r[0], r[1])
        else:
            f.addRow(r)
    return g


def _button(text, primary=False):
    b = QtWidgets.QPushButton(_esc_amp(text))
    if primary:
        b.setObjectName("primary")
    return b


class _RightSplitter(QtWidgets.QSplitter):
    """Vertical splitter that keeps a KpiStrip inserted at the top compact."""

    def insertWidget(self, index: int, widget: QtWidgets.QWidget):
        super().insertWidget(index, widget)
        if index == 0 and self.count() >= 2:
            if isinstance(widget, KpiStrip) or widget.findChildren(KpiStrip):
                th = 58
                widget.setProperty("results_row", True)            # KpiStrip then sets the height by its cards
                widget.setMaximumHeight(th)
                widget.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
                self.setStretchFactor(0, 0)
                self.setStretchFactor(1, 1)
                self.setCollapsible(0, False)
                self.setSizes([th, 760] + [160] * max(0, self.count() - 2))


class SideOrStack(QtWidgets.QSplitter):
    """Two views side by side, or one above the other when the page is narrow (with the theory open). `inner` turns the other way."""

    def __init__(self, first, second, sizes, narrow=700, inner=None):
        super().__init__()
        self.sizes_wide, self.narrow, self.inner = sizes, narrow, inner
        self.addWidget(first)
        self.addWidget(second)
        self.setSizes(sizes)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        H, V = QtCore.Qt.Horizontal, QtCore.Qt.Vertical
        way = V if e.size().width() < self.narrow else H
        if way != self.orientation():
            self.setOrientation(way)
            self.setSizes(self.sizes_wide)
            if self.inner is not None:
                self.inner.setOrientation(H if way == V else V)
                self.inner.setSizes([1000, 1000])


class CollapsibleGroup(QtWidgets.QWidget):
    """Compact collapsible group box (for Advanced solver/display inputs)."""

    def __init__(self, title: str, rows, expanded: bool = False, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 2, 0, 2)
        v.setSpacing(2)
        self._title = title
        self._toggle = QtWidgets.QToolButton()
        self._toggle.setCheckable(True)
        self._toggle.setChecked(expanded)
        self._toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._toggle.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow)
        self._toggle.setText(f" {title}")
        self._toggle.setObjectName("fold")
        self._toggle.toggled.connect(self._on_toggled)
        v.addWidget(self._toggle)
        self._body = _group("", rows)
        self._body.setVisible(expanded)
        v.addWidget(self._body)

    def _on_toggled(self, checked: bool):
        self._toggle.setArrowType(QtCore.Qt.ArrowType.DownArrow if checked else QtCore.Qt.ArrowType.RightArrow)
        self._body.setVisible(checked)

    def set_expanded(self, expanded: bool):
        self._toggle.setChecked(bool(expanded))


def _collapsible_group(title: str, rows, expanded: bool = False) -> CollapsibleGroup:
    return CollapsibleGroup(title, rows, expanded=expanded)


class ResultTabs(QtWidgets.QTabWidget):
    """Result tabs of a page. `gather(keep)` leaves the named tabs in front and
    moves the others one level down, under More; selecting a tab by its widget
    or its name works for both."""
    more = None

    def gather(self, keep):
        rest = [i for i in range(self.count()) if self.tabText(i).replace("&&", "&") not in keep]
        if not rest or self.more is not None:
            return
        self.more = QtWidgets.QTabWidget()
        for i in reversed(rest):
            w, name = self.widget(i), self.tabText(i)
            self.removeTab(i)
            self.more.insertTab(0, w, name)
        self.more.setCurrentIndex(0)
        self.addTab(self.more, "More")
        self.setCurrentIndex(0)

    def setCurrentWidget(self, w):
        if self.more is not None and self.more.indexOf(w) >= 0:
            self.more.setCurrentWidget(w)
            w = self.more
        super().setCurrentWidget(w)

    def shown(self):
        """The view on the screen (also when it is under More)."""
        w = self.currentWidget()
        return self.more.currentWidget() if w is not None and w is self.more else w

    def shown_name(self):
        t = self.more if self.more is not None and self.currentWidget() is self.more else self
        return t.tabText(t.currentIndex()).replace("&&", "&")

    def show_name(self, name):
        for t in filter(None, (self, self.more)):
            for i in range(t.count()):
                if t.tabText(i).replace("&&", "&") == name:
                    self.setCurrentWidget(t.widget(i))
                    return True
        return False


class Page(QtWidgets.QWidget):
    """Controls on the left, views on the right."""
    hint = ""                                # short text next to the title in the bar
    MAIN_TABS = ()                           # tabs in front, the others go under More; empty: all in front
    FLOATING = True                          # the inputs are a card over the 3D view; False: a column of their own
    MORE_INPUTS = ()                         # titles of the input groups folded under "More options"

    def __init__(self, win, controls_width=(340, 460)):
        super().__init__()
        self.win = win
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QtWidgets.QSplitter()
        self.split = split
        self.live: list = []                 # (widget, LiveText): theory that follows the inputs, for the tab with this widget
        lay.addWidget(split)
        scroll = QtWidgets.QScrollArea()
        self.controls_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(min(controls_width[0], 290))
        scroll.setMaximumWidth(max(controls_width[1], 360))
        self.controls = QtWidgets.QWidget()
        self.controls.setMinimumWidth(0)
        self.controls.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.form = QtWidgets.QVBoxLayout(self.controls)
        self.form.setContentsMargins(6, 6, 8, 6)
        scroll.setWidget(self.controls)
        scroll.setObjectName("inputs_card" if self.FLOATING else "inputs_column")
        self.right = _RightSplitter(QtCore.Qt.Vertical)
        self.tabs = ResultTabs()
        self.right.addWidget(self.tabs)
        self.stage = Stage(self, self.right, scroll, min(controls_width[0] + 15, 340) if self.FLOATING else min(controls_width[0] + 15, 380))
        split.addWidget(self.stage)
        split.setStretchFactor(0, 1)

    # ---- the part of the theory that follows the inputs, shown in the Theory panel
    def live_text(self, widget=None, lesson=False, diagram=None) -> LiveText:
        """Theory for the tab that shows `widget`, or for all tabs. A lesson opens the panel by itself."""
        t = LiveText(self, lesson, diagram)
        self.live.append((widget, t))
        return t

    def current_live(self):
        shown = self.tabs.shown()
        for w, t in self.live:
            if w is None or w is shown or (shown is not None and shown.isAncestorOf(w)):
                return t
        return None

    def _fit_left_controls(self):
        """Prevent wide ComboBoxes/Labels from overflowing and clipping inside the left inspector."""
        if not hasattr(self, "controls"):
            return
        for cb in self.controls.findChildren(QtWidgets.QComboBox):
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
            cb.setMinimumWidth(0)
            cb.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        for lbl in self.controls.findChildren(QtWidgets.QLabel):
            # Only wrap multi-word / descriptive labels (leave short form-row labels neat)
            txt = lbl.text()
            if len(txt) > 18 or "<br" in txt or "<p" in txt or "\n" in txt:
                lbl.setWordWrap(True)
            lbl.setMinimumWidth(0)
        for grp in self.controls.findChildren(QtWidgets.QGroupBox):
            grp.setMinimumWidth(0)
        for le in self.controls.findChildren(QtWidgets.QLineEdit):
            if not isinstance(le.parent(), QtWidgets.QAbstractSpinBox):
                le.setMinimumWidth(0)

    def showEvent(self, e):
        super().showEvent(e)
        self._fit_left_controls()

    def result_rows(self):
        """The rows (name, value) of the results card; None: those of the page's KpiStrip."""
        return None

    def show_results(self):
        self.stage.arrange()

    def note(self, text, _kind=""):
        """A short state message next to the page title (e.g. "3 found")."""
        self.hint = text
        if self.win.current_page() is self:
            self.win.page_hint.setText(text)

    def toggle_controls(self):
        """Show or hide the left inspector pane so plots can use full width."""
        sc = getattr(self, "controls_scroll", None)
        if sc is not None:
            sc.setVisible(not sc.isVisible())

    def add_bottom(self, title, widget, height=190):
        box = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(6, 4, 6, 0)
        lab = QtWidgets.QLabel(title)
        lab.setObjectName("section")
        v.addWidget(lab)
        v.addWidget(widget)
        self.right.addWidget(box)
        if self.FLOATING and isinstance(widget, Table):        # an empty table takes no room
            from shiboken6 import isValid

            def fill(*_):
                if not isValid(box) or not isValid(self.stage):   # the window is closing
                    return
                if not self.stage._busy and box.isHidden() == (widget.rowCount() > 0):
                    box.setVisible(widget.rowCount() > 0)
                    self.stage._soon.start()
            for sig in (widget.model().rowsInserted, widget.model().rowsRemoved, widget.model().modelReset):
                sig.connect(fill)
            box.setVisible(widget.rowCount() > 0)
        ti = max(0, self.right.indexOf(self.tabs))
        for i in range(self.right.count()):
            self.right.setStretchFactor(i, 1 if i == ti else 0)
        sizes = []
        for i in range(self.right.count()):
            if i < ti:
                sizes.append(min(self.right.widget(i).maximumHeight(), 134))
            elif i == ti:
                sizes.append(660)
            else:
                sizes.append(height)
        self.right.setSizes(sizes)
        return box

    def arrange(self):
        """Called once by the window when the page is complete."""
        if self.MAIN_TABS:
            self.tabs.gather(self.MAIN_TABS)
            if self.tabs.more is not None:
                self.tabs.more.currentChanged.connect(lambda *_: self.stage.arrange())

    def _fold_inputs(self):
        folded = [self.form.itemAt(i).widget() for i in range(self.form.count())]
        folded = [g for g in folded if isinstance(g, QtWidgets.QGroupBox) and g.title().replace("&&", "&") in self.MORE_INPUTS]
        if folded:
            at = min(self.form.indexOf(g) for g in folded)
            for g in folded:
                self.form.removeWidget(g)
            self.more_options = CollapsibleGroup("More options", folded)
            self.form.insertWidget(at, self.more_options)

    def finish(self):
        self._fold_inputs()
        if self.FLOATING:                                      # a text for results takes no room before there are any
            for i in range(self.form.count()):
                w = self.form.itemAt(i).widget()
                if isinstance(w, QtWidgets.QTextBrowser):
                    def show(w=w):
                        w.setVisible(bool(w.toPlainText().strip()))
                    w.textChanged.connect(show)
                    show()
        self.form.addStretch(1)
        # banner for input problems (Page.problems), above the controls
        self.banner = QtWidgets.QLabel()
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        self.banner.hide()
        self.form.insertWidget(0, self.banner)
        from .background import BACKGROUND
        words = BACKGROUND.get(type(self).__name__)
        if words:                                              # what the object is and how it is computed: always open
            self.background = QtWidgets.QLabel(words)
            self.background.setObjectName("background")
            self.background.setWordWrap(True)
            self.background_box = _group("Background", [self.background])
            self.form.insertWidget(1, self.background_box)
        for T, sig in ((QtWidgets.QAbstractSpinBox, "editingFinished"), (QtWidgets.QComboBox, "currentIndexChanged"),
                       (QtWidgets.QCheckBox, "toggled")):
            for w in self.controls.findChildren(T):
                getattr(w, sig).connect(self.check_inputs)
        for T in (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox):
            for w in self.controls.findChildren(T):
                w.valueChanged.connect(self.check_inputs)
        for w in self.controls.findChildren(QtWidgets.QDateEdit):
            w.dateChanged.connect(self.check_inputs)
        for w in self.controls.findChildren(QtWidgets.QLineEdit):
            if not isinstance(w.parent(), QtWidgets.QAbstractSpinBox):
                w.textChanged.connect(self.check_inputs)
        for w in self.controls.findChildren(QtWidgets.QTableWidget):
            w.cellChanged.connect(self.check_inputs)
        self._fit_left_controls()
        QtCore.QTimer.singleShot(0, self.check_inputs)

    # ---- inline input checks: pages override problems(); the primary
    # (Compute) buttons are disabled while any problem is listed
    def problems(self):
        return []

    def check_inputs(self, *_):
        if not hasattr(self, "banner") or type(self).problems is Page.problems:
            return []                    # pages without checks keep full control of their buttons
        try:
            probs = list(self.problems())
        except Exception as exc:  # noqa: BLE001 (a check must never break the page)
            probs = [f"input check failed: {exc}"]
        self.banner.setText("<br>".join("⚠ " + p for p in probs))
        self.banner.setVisible(bool(probs))
        guarded = getattr(self, "guarded_buttons", None)
        for b in (guarded() if guarded else [b for b in self.findChildren(QtWidgets.QPushButton)
                                             if b.objectName() == "primary"]):
            b.setEnabled(not probs)
        return probs

    # ---- worker jobs: the window records the last run of each job per page
    # (inputs, callback) for Copy as Python and for restoring results with a session
    def run(self, name, on_done, guard=None, **kw):
        # for the script of the whole page, whoever takes the result
        jobs = self.__dict__.setdefault("_tab_jobs", {})
        jobs.pop(name, None)
        jobs[name] = dict(kw=kw, seq=getattr(self.win, "_seq", 0) + 0.5)
        self.win.run(name, on_done, guard=guard, **kw)

    def session_payload(self, job):
        """The result to keep for `job` when a session is saved, if the page
        has added to it since the job finished (refinements, selections);
        None keeps the payload as the job returned it."""
        return None

    def selection(self):
        """What is chosen in a list of the page, to keep with a session (None: nothing beyond the input widgets)."""
        return None

    def restore_selection(self, value):
        """Choose again what selection() returned."""

    def theme_changed(self):
        """Redraw what does not follow the colours of the application by itself."""

    def unit_model(self):
        """CR3BP model whose LU/TU the page's plots use (None: no unit toggle).
        Default: from a `system` combo holding a CR3BP system key."""
        sysw = getattr(self, "system", None)
        if isinstance(sysw, QtWidgets.QComboBox) and sysw.currentText() in SYSTEMS:
            from ..models import CR3BP
            try:
                return CR3BP.system(sysw.currentText())
            except Exception:  # noqa: BLE001
                return None
        return None
