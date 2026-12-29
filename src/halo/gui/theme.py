"""Modern design system, themes (dark / light / high-contrast), and reusable
layout widgets for ``halo-gui``.

Provides:
  * ``apply_theme(app, name)`` — ``'dark'``, ``'light'``, ``'contrast'``
  * ``CollapsibleSection`` — smooth Basic/Advanced progressive disclosure
  * ``FlowLayout`` — responsive wrapping toolbar (prevents horizontal overflow)
  * ``KpiStrip`` — compact floating/top metric cards (Δv, C3, TOF, status)
  * ``EmptyState`` — friendly onboarding card with purpose & 1-click examples
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

# colour of a body in the plots and scenes
BODY_COLORS = {"SUN": (255, 200, 40), "MERCURY": (170, 160, 150), "VENUS": (230, 190, 120), "EARTH": (80, 150, 255),
          "MARS": (230, 100, 60), "JUPITER": (220, 170, 120), "SATURN": (230, 210, 140), "URANUS": (140, 220, 230),
          "NEPTUNE": (90, 120, 240), "MOON": (190, 190, 190), "IO": (235, 215, 110), "EUROPA": (205, 190, 170),
          "GANYMEDE": (170, 160, 150), "CALLISTO": (140, 130, 120), "TITAN": (230, 180, 90),
          "ENCELADUS": (225, 235, 245), "TRITON": (215, 200, 200), "PLUTO": (215, 190, 165), "CHARON": (170, 170, 175)}

THEMES = {
    "dark": dict(
        name="Dark",
        bg="#11151d", bg_alt="#171c27", surface="#1c2230", surface_hi="#252d3f",
        nav="#0c0f15", nav_sel="#1c2b45", border="#2a3346", border_hi="#3d4b66",
        text="#e6eaf2", text_dim="#95a0b5", text_muted="#687388",
        accent="#4da3ff", accent_bg="#2463c9", accent_hi="#3475df",
        ok="#44d07b", ok_bg="#163324", warn="#f5b951", warn_bg="#362812",
        err="#ff7066", err_bg="#3a1919",
        glass="rgba(20, 25, 36, 222)", pg_bg=(14, 18, 25), pg_fg=(205, 212, 224),
    ),
    "light": dict(
        name="Light",
        bg="#f4f6fa", bg_alt="#ebeff5", surface="#ffffff", surface_hi="#e6ecf5",
        nav="#e9edf4", nav_sel="#d4e3fa", border="#cfd7e6", border_hi="#9fb0cc",
        text="#182030", text_dim="#4c5870", text_muted="#738099",
        accent="#1d5fc4", accent_bg="#2366cf", accent_hi="#1b54ad",
        ok="#1b8749", ok_bg="#ddf4e6", warn="#9a6400", warn_bg="#fdf0d5",
        err="#c0312b", err_bg="#fce2e0",
        glass="rgba(255, 255, 255, 232)", pg_bg=(250, 251, 253), pg_fg=(30, 38, 52),
    ),
    "contrast": dict(
        name="High Contrast",
        bg="#05070a", bg_alt="#0c1016", surface="#10151e", surface_hi="#1c2433",
        nav="#000000", nav_sel="#0f3460", border="#52607a", border_hi="#8aa4d0",
        text="#ffffff", text_dim="#d4dceb", text_muted="#9fb0cc",
        accent="#6ec1ff", accent_bg="#1860c8", accent_hi="#2a78e8",
        ok="#5ef296", ok_bg="#0c3a20", warn="#ffd166", warn_bg="#423000",
        err="#ff8078", err_bg="#4a0f0f",
        glass="rgba(8, 11, 17, 246)", pg_bg=(5, 7, 10), pg_fg=(255, 255, 255),
    ),
}

_CURRENT = "dark"


def current_theme() -> str:
    return _CURRENT


def tokens() -> dict:
    """The colours of the current theme, for text written in HTML."""
    return THEMES[_CURRENT]


def build_stylesheet(name: str = "dark") -> str:
    t = THEMES.get(name, THEMES["dark"])
    return f"""
QWidget {{ font-size: 13px; color: {t['text']}; }}
QMainWindow, QDialog {{ background: {t['bg']}; }}
QListWidget#nav {{
    background: {t['nav']}; border: none; border-right: 1px solid {t['border']};
    font-size: 13px; padding: 6px 6px; outline: none;
}}
QListWidget#nav::item {{ padding: 5px 10px; color: {t['text_dim']}; border-radius: 7px; }}
QLabel#nav_head {{
    background: {t['nav']}; color: {t['text_muted']}; font-size: 12px; font-weight: 600; padding: 12px 0 2px 10px;
}}
QListWidget#nav::item:hover {{ background: {t['surface']}; color: {t['text']}; }}
QListWidget#nav::item:selected {{
    background: {t['nav_sel']}; color: {t['text']}; font-weight: 600;
}}
QPushButton, QToolButton {{
    padding: 5px 11px; border-radius: 5px; background: {t['surface_hi']};
    color: {t['text']}; border: 1px solid {t['border']};
}}
QPushButton:hover, QToolButton:hover {{ border-color: {t['border_hi']}; background: {t['surface']}; }}
QPushButton#primary {{
    background: {t['accent_bg']}; border: 1px solid {t['accent']};
    color: #ffffff; font-weight: 600;
}}
QPushButton#primary:hover {{ background: {t['accent_hi']}; }}
QPushButton:disabled, QPushButton#primary:disabled {{
    background: {t['bg_alt']}; color: {t['text_muted']}; border: 1px solid {t['border']};
}}
QPushButton#starter {{
    text-align: left; padding: 11px 14px; font-size: 13px;
    background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 7px;
}}
QPushButton#starter:hover {{ border-color: {t['accent']}; background: {t['surface_hi']}; }}
QPushButton#collapse_btn {{
    text-align: left; font-weight: 600; color: {t['accent']};
    background: transparent; border: none; padding: 4px 2px;
}}
QPushButton#collapse_btn:hover {{ color: {t['text']}; }}
QToolButton#step:checked {{ background: {t['accent_bg']}; border-color: {t['accent']}; color: #ffffff; font-weight: 600; }}
QToolButton#fold {{ border: none; color: {t['accent']}; font-weight: 600; font-size: 12px; padding: 4px 8px; }}
QToolButton#fold:hover {{ color: {t['text']}; }}
QGroupBox {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 7px; margin-top: 14px; padding: 10px 8px 8px 8px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 10px; padding: 0 4px;
    color: {t['accent']}; font-weight: 600; font-size: 12px;
}}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateEdit, QTextBrowser, QPlainTextEdit, QListWidget, QTreeWidget {{
    background: {t['bg_alt']}; color: {t['text']}; border: 1px solid {t['border']};
    border-radius: 4px; padding: 3px 6px;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QDateEdit:focus {{
    border-color: {t['accent']};
}}
QTabWidget::pane {{ border: none; background: {t['bg']}; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{
    background: transparent; color: {t['text_dim']}; padding: 5px 12px; border: 1px solid transparent; border-radius: 7px; margin: 5px 1px;
}}
QTabBar::tab:hover {{ color: {t['text']}; }}
QTabBar::tab:selected {{ background: {t['surface_hi']}; color: {t['text']}; border-color: {t['border_hi']}; }}
QScrollArea#inputs_card, QFrame#glass {{ background: {t['glass']}; border: 1px solid {t['border']}; border-radius: 12px; }}
QScrollArea#inputs_card > QWidget > QWidget {{ background: transparent; }}
QScrollArea#inputs_card QGroupBox {{ background: transparent; border: none; margin-top: 18px; padding: 4px 4px 4px 4px; }}
QScrollArea#inputs_card QGroupBox::title {{ left: 0; font-size: 13px; color: {t['text']}; }}
QScrollArea#inputs_column {{ border: none; border-right: 1px solid {t['border']}; }}
QLabel#fact_name {{ color: {t['text_dim']}; font-size: 12px; background: transparent; }}
QLabel#fact_value {{ color: {t['text']}; font-size: 12px; font-weight: 600; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t['border_hi']}; border-radius: 3px; min-height: 28px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; height: 0; }}
QLabel#hint {{ color: {t['text_dim']}; font-size: 12px; }}
QLabel#background {{ color: {t['text']}; font-size: 12px; }}
QLabel#section {{ color: {t['accent']}; font-weight: 600; font-size: 12px; }}
QLabel#banner {{
    background: {t['warn_bg']}; color: {t['warn']}; border: 1px solid {t['warn']};
    border-radius: 5px; padding: 6px 8px;
}}
QFrame#page_bar {{ background: {t['surface']}; border-bottom: 1px solid {t['border']}; }}
QPushButton#bar_button {{ background: transparent; border: 1px solid transparent; padding: 4px 10px; color: {t['text_dim']}; }}
QPushButton#bar_button:hover {{ border-color: {t['border_hi']}; color: {t['text']}; }}
QPushButton#bar_button:checked {{ background: {t['nav_sel']}; color: {t['text']}; }}
QFrame#theory_drawer {{ background: {t['bg']}; border-left: 1px solid {t['border']}; }}
QFrame#theory_drawer QTextBrowser {{ border: none; background: {t['bg']}; }}
QLabel#h1 {{ font-size: 24px; font-weight: 700; }}
QLabel#h2 {{ font-size: 16px; font-weight: 600; margin-top: 8px; }}
QLabel#h3 {{ font-size: 13px; font-weight: 600; }}
QLabel#card_title {{ font-size: 13px; font-weight: 600; }}
QPushButton#card {{ text-align: left; background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 8px; }}
QPushButton#card:hover {{ border-color: {t['accent']}; background: {t['surface_hi']}; }}
QLabel#page_title {{ font-size: 16px; font-weight: 700; color: {t['text']}; }}
QLabel#page_goal {{ font-size: 12px; color: {t['text_dim']}; }}
QFrame#kpi_card {{
    background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 4px 10px;
}}
QLabel#kpi_label {{ font-size: 10px; color: {t['text_muted']}; font-weight: 600; }}
QLabel#kpi_value {{ font-size: 14px; font-weight: 700; color: {t['text']}; }}
QLabel#pill_ok {{ background: {t['ok_bg']}; color: {t['ok']}; border: 1px solid {t['ok']}; border-radius: 9px; padding: 1px 8px; font-size: 11px; font-weight: 600; }}
QLabel#pill_warn {{ background: {t['warn_bg']}; color: {t['warn']}; border: 1px solid {t['warn']}; border-radius: 9px; padding: 1px 8px; font-size: 11px; font-weight: 600; }}
QLabel#pill_err {{ background: {t['err_bg']}; color: {t['err']}; border: 1px solid {t['err']}; border-radius: 9px; padding: 1px 8px; font-size: 11px; font-weight: 600; }}
QLabel#pill_info {{ background: {t['nav_sel']}; color: {t['accent']}; border: 1px solid {t['accent']}; border-radius: 9px; padding: 1px 8px; font-size: 11px; font-weight: 600; }}
QTableWidget {{ gridline-color: {t['border']}; background: {t['bg_alt']}; alternate-background-color: {t['surface']}; }}
QHeaderView::section {{ background: {t['surface']}; color: {t['text_dim']}; padding: 4px 6px; border: 1px solid {t['border']}; font-weight: 600; }}
QSplitter::handle {{ background: {t['border']}; width: 2px; height: 2px; }}
QStatusBar {{ background: {t['nav']}; border-top: 1px solid {t['border']}; color: {t['text_dim']}; }}
QDockWidget::title {{ background: {t['surface']}; padding: 5px 8px; font-weight: 600; color: {t['text_dim']}; }}
"""


def apply_theme(app: QtWidgets.QApplication, name: str = "dark") -> None:
    global _CURRENT
    if name not in THEMES:
        name = "dark"
    _CURRENT = name
    t = THEMES[name]
    app.setStyle("Fusion")
    QtCore.QLocale.setDefault(QtCore.QLocale(QtCore.QLocale.English, QtCore.QLocale.UnitedStates))
    p = QtGui.QPalette()
    for role, hx in (
        (QtGui.QPalette.Window, t["bg"]),
        (QtGui.QPalette.WindowText, t["text"]),
        (QtGui.QPalette.Base, t["bg_alt"]),
        (QtGui.QPalette.AlternateBase, t["surface"]),
        (QtGui.QPalette.Text, t["text"]),
        (QtGui.QPalette.Button, t["surface_hi"]),
        (QtGui.QPalette.ButtonText, t["text"]),
        (QtGui.QPalette.Highlight, t["accent_bg"]),
        (QtGui.QPalette.HighlightedText, "#ffffff"),
        (QtGui.QPalette.ToolTipBase, t["surface"]),
        (QtGui.QPalette.ToolTipText, t["text"]),
        (QtGui.QPalette.PlaceholderText, t["text_muted"]),
    ):
        p.setColor(role, QtGui.QColor(hx))
    app.setPalette(p)
    app.setStyleSheet(build_stylesheet(name))
    pg.setConfigOptions(antialias=True, background=t["pg_bg"], foreground=t["pg_fg"])


class FlowLayout(QtWidgets.QLayout):
    """Responsive wrapping layout for toolbars so controls never clip off-screen."""

    def __init__(self, parent=None, margin: int = 0, hspacing: int = 6, vspacing: int = 4):
        super().__init__(parent)
        self.setContentsMargins(margin, margin, margin, margin)
        self._hs = hspacing
        self._vs = vspacing
        self._items: list[QtWidgets.QLayoutItem] = []
        # Qt calls this object for as long as the layout exists, so Python must not free it earlier
        alive, key = FlowLayout._alive, id(self)
        alive[key] = self
        self.destroyed.connect(lambda *_: alive.pop(key, None))

    _alive: dict = {}

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QtCore.QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        sz = QtCore.QSize()
        for it in self._items:
            sz = sz.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return sz + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do_layout(self, rect, test_only):
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = eff.x(), eff.y(), 0
        for it in self._items:
            sh = it.sizeHint()
            nxt = x + sh.width() + self._hs
            if nxt - self._hs > eff.right() and line_h > 0:
                x = eff.x()
                y += line_h + self._vs
                nxt = x + sh.width() + self._hs
                line_h = 0
            if not test_only:
                it.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), sh))
            x = nxt
            line_h = max(line_h, sh.height())
        return y + line_h - rect.y() + m.bottom()


class CollapsibleSection(QtWidgets.QWidget):
    """Toggleable section for Basic / Advanced progressive disclosure."""

    def __init__(self, title: str, expanded: bool = False, parent=None):
        super().__init__(parent)
        self._title = title
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 2)
        v.setSpacing(2)
        self.btn = QtWidgets.QPushButton()
        self.btn.setObjectName("collapse_btn")
        self.btn.setCheckable(True)
        self.btn.setChecked(expanded)
        self.btn.toggled.connect(self._toggle)
        v.addWidget(self.btn)
        self.body = QtWidgets.QWidget()
        self.body_layout = QtWidgets.QFormLayout(self.body)
        self.body_layout.setContentsMargins(10, 4, 4, 6)
        self.body_layout.setLabelAlignment(QtCore.Qt.AlignRight)
        v.addWidget(self.body)
        self._toggle(expanded)

    def add_row(self, label_or_widget, widget=None):
        if widget is None:
            self.body_layout.addRow(label_or_widget)
        else:
            self.body_layout.addRow(label_or_widget, widget)

    def _toggle(self, on: bool):
        self.btn.setText(("▾ " if on else "▸ ") + self._title)
        self.body.setVisible(on)


class KpiStrip(QtWidgets.QWidget):
    """Compact horizontal strip of metric cards (Δv, C3, TOF, mass, stability)."""
    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lay = FlowLayout(self, margin=4, hspacing=6, vspacing=4)
        self._cards: dict[str, tuple[QtWidgets.QFrame, QtWidgets.QLabel]] = {}
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def _fit(self):
        """As high as the rows of cards need in this width; in a splitter the rest goes to the view below."""
        if not self._cards or self.width() < 50:
            return
        for card, _ in self._cards.values():
            card.ensurePolished()
            card.layout().activate()
        h = self._lay.heightForWidth(self.width())
        if h == self.minimumHeight() == self.maximumHeight():
            return
        self.setFixedHeight(h)
        box = self
        while box is not None and not box.property("results_row"):
            box = box.parentWidget()
        if box is None:                                            # inside a tab: its layout makes the room
            return
        if box is not self:
            m = box.layout().contentsMargins()
            h += m.top() + m.bottom()
            box.setFixedHeight(h)
        up = box.parentWidget()
        if up.count() > 1:
            i, sizes = up.indexOf(box), up.sizes()
            k = i + 1 if i + 1 < len(sizes) else i - 1
            sizes[k] = max(sizes[k] + sizes[i] - h, 1)
            sizes[i] = h
            up.setSizes(sizes)

    def event(self, e):
        out = super().event(e)
        if e.type() in (QtCore.QEvent.LayoutRequest, QtCore.QEvent.Resize, QtCore.QEvent.Show):
            self._fit()
        return out

    def set_metrics(self, items: list[tuple[str, str]]):
        while self._lay.count():
            it = self._lay.takeAt(0)
            if it and it.widget():
                w = it.widget()
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._cards.clear()
        for label, value in items:
            card = QtWidgets.QFrame()
            card.setObjectName("kpi_card")
            cv = QtWidgets.QVBoxLayout(card)
            cv.setContentsMargins(8, 3, 8, 3)
            cv.setSpacing(0)
            kl = QtWidgets.QLabel(label.upper())
            kl.setObjectName("kpi_label")
            kv = QtWidgets.QLabel(str(value))
            kv.setObjectName("kpi_value")
            cv.addWidget(kl)
            cv.addWidget(kv)
            self._lay.addWidget(card)
            self._cards[label] = (card, kv)
        self.changed.emit()

    def update_metric(self, label: str, value: str):
        if label in self._cards:
            self._cards[label][1].setText(str(value))
            self.changed.emit()

    def metrics(self):
        return [(k, v.text()) for k, (_, v) in self._cards.items()]


class EmptyState(QtWidgets.QWidget):
    """Onboarding card explaining what a view does with 1-click starter buttons."""

    def __init__(self, heading: str, body: str, actions: list[tuple[str, callable]] = (), parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.addStretch(1)
        box = QtWidgets.QFrame()
        box.setObjectName("kpi_card")
        box.setMaximumWidth(560)
        bv = QtWidgets.QVBoxLayout(box)
        bv.setContentsMargins(20, 18, 20, 18)
        bv.setSpacing(8)
        h = QtWidgets.QLabel(heading)
        h.setObjectName("page_title")
        h.setWordWrap(True)
        b = QtWidgets.QLabel(body)
        b.setObjectName("hint")
        b.setWordWrap(True)
        bv.addWidget(h)
        bv.addWidget(b)
        if actions:
            row = FlowLayout(hspacing=8, vspacing=6)
            for idx, (label, fn) in enumerate(actions):
                btn = QtWidgets.QPushButton(label)
                if idx == 0:
                    btn.setObjectName("primary")
                btn.clicked.connect(fn)
                row.addWidget(btn)
            bv.addSpacing(4)
            bv.addLayout(row)
        wrap = QtWidgets.QHBoxLayout()
        wrap.addStretch(1); wrap.addWidget(box); wrap.addStretch(1)
        v.addLayout(wrap)
        v.addStretch(1)
