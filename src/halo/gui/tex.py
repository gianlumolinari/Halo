"""LaTeX in the text panels of the app, typeset while the app runs.

    box = layout(r"C = \\begin{bmatrix} \\cos a & \\sin a \\\\ -\\sin a & \\cos a \\end{bmatrix}")
    view = MathView(); view.set_math("Newton's step $\\Delta X = -DF^{-1}F$ and a display $$\\dot x = f(x)$$")

Matplotlib's mathtext sets the formulas in Computer Modern as outlines, so they are sharp at every size and take the
colour of the theme. Matrices (bmatrix, pmatrix) and lines aligned at & (aligned), which mathtext does not know, are
put together here from their elements.
"""
from __future__ import annotations

import html as _html
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

SIZE = 15.0                                # font size of a display [px]; inline formulas are a little smaller
MIDDLE = 0.15                              # Qt centres an inline picture this far above the baseline of the text [em]
_ENV = re.compile(r"\\begin\{(bmatrix|pmatrix|aligned)\}(.*?)\\end\{\1\}", re.S)
_INDENT = r"\quad "                                         # begins a line that goes on with a sum
_NUMBER = re.compile(r"-?[\d.,]+")
_TOKEN = re.compile(r"\d+\.?\d*|\\cdot|\\times10\^\{-?\d+\}|\\ \\mathrm\{[^{}]*\}|\^2|\^\\circ|[-+()]")


@dataclass(frozen=True)
class Box:
    """Outlines of a formula; the baseline is y = 0 and y points down."""
    path: QtGui.QPainterPath
    width: float
    up: float                              # height above the baseline
    down: float                            # depth below it

    @property
    def height(self):
        return self.up + self.down


@lru_cache(maxsize=4000)
def _math(tex: str, size: float) -> Box:
    """One formula without matrices."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath, text_to_path
    font = FontProperties(size=size, math_fontfamily="cm")
    s = "$" + tex.replace(r"^\circ", r"^{\circ}") + "$"                      # in braces it is a sign, not an operator with space around it
    t = TextPath((0, 0), s, size=size, prop=font)
    w, h, d = text_to_path.get_text_width_height_descent(s, font, True)
    out = QtGui.QPainterPath()
    out.setFillRule(QtCore.Qt.WindingFill)
    v, c, i = t.vertices, t.codes, 0
    while c is not None and i < len(c):
        x, y = v[i][0], -v[i][1]
        if c[i] == 1:
            out.moveTo(x, y)
        elif c[i] == 2:
            out.lineTo(x, y)
        elif c[i] == 3:
            out.quadTo(x, y, v[i + 1][0], -v[i + 1][1])
            i += 1
        elif c[i] == 4:
            out.cubicTo(x, y, v[i + 1][0], -v[i + 1][1], v[i + 2][0], -v[i + 2][1])
            i += 2
        elif c[i] == 79:
            out.closeSubpath()
        i += 1
    d = abs(d)
    return Box(out, float(w), float(h - d), float(d))


def _join(boxes, gap=0.0) -> Box:
    p, x = QtGui.QPainterPath(), 0.0
    p.setFillRule(QtCore.Qt.WindingFill)
    for b in boxes:
        p.addPath(b.path.translated(x, 0.0))
        x += b.width + gap
    return Box(p, max(0.0, x - gap), max([b.up for b in boxes], default=0.0), max([b.down for b in boxes], default=0.0))


def _digits(tex: str, size: float) -> Box:
    """A number from its digits: numbers change all the time, and setting each one anew is slow."""
    zero = _math("0", size)
    point = _math("0.0", size).width - 2.0 * zero.width
    boxes = [_math(q, size) for q in tex]
    return _join([Box(b.path, point, b.up, b.down) if q in ".," else b for q, b in zip(tex, boxes)])


def _operator(tex: str, size: float) -> Box:
    """=, +, - or \\cdot between two terms, with the space around it."""
    b, wide = _math(tex, size), _math(f"1{tex} 1", size).width - 2.0 * _math("1", size).width
    return Box(b.path.translated(0.5 * (wide - b.width), 0.0), wide, b.up, b.down)


def _arithmetic(tex: str, size: float) -> Box | None:
    """A sum of products of numbers, put together from its digits; None if there is anything else in it."""
    parts, at, before = [], 0, ""
    if tex.startswith(_INDENT):                              # the rest of a sum that began in the line above
        parts, at, before = [Box(QtGui.QPainterPath(), size, 0.0, 0.0)], len(_INDENT), "1"
    for m in _TOKEN.finditer(tex, at):
        if tex[at:m.start()].strip():
            return None
        s, at = m.group(), m.end()
        if s[0].isdigit():
            parts.append(_digits(s, size))
        elif s in "+-" and before in ("", "("):              # a sign
            parts.append(_math(s, size))
        elif s in ("+", "-", "\\cdot"):
            parts.append(_operator(s, size))
        elif s.startswith("\\times"):
            parts += [_operator("\\times", size), _math(s[6:], size)]
        elif s[0] == "^":
            parts.append(_power(s, size))
        else:
            parts.append(_math(s, size))
        before = s
    return None if tex[at:].strip() else _join(parts)


def _power(s: str, size: float) -> Box:
    b, one = _math("1" + s, size), _math("1", size)
    cut = QtGui.QPainterPath()
    cut.setFillRule(QtCore.Qt.WindingFill)
    cut.addPath(b.path)
    base = one.path.elementCount()                           # leave out the base, which comes first
    p, i = QtGui.QPainterPath(), base
    p.setFillRule(QtCore.Qt.WindingFill)
    while i < cut.elementCount():
        e = cut.elementAt(i)
        if e.type == QtGui.QPainterPath.MoveToElement:
            p.moveTo(e.x, e.y)
        elif e.type == QtGui.QPainterPath.LineToElement:
            p.lineTo(e.x, e.y)
        elif e.type == QtGui.QPainterPath.CurveToElement:
            f, g = cut.elementAt(i + 1), cut.elementAt(i + 2)
            p.cubicTo(e.x, e.y, f.x, f.y, g.x, g.y)
            i += 2
        i += 1
    return Box(p.translated(-one.width, 0.0), b.width - one.width, b.up, b.down)


def _sides(tex: str):
    """The parts between the equals signs that are not inside braces or \\left ... \\right."""
    depth, at, out = 0, 0, []
    for m in re.finditer(r"\\left|\\right|\\.|[{}=]", tex):
        s = m.group()
        depth += (s in ("{", "\\left")) - (s in ("}", "\\right"))
        if s == "=" and depth == 0:
            out.append(tex[at:m.start()])
            at = m.end()
    return out + [tex[at:]]


@lru_cache(maxsize=4000)
def _plain(tex: str, size: float) -> Box:
    """A formula without matrices. The sides of an equation that are only numbers are put together from digits."""
    sides = _sides(tex)
    boxes = [_arithmetic(s, size) if re.search(r"\d\.\d\d", s) else None for s in sides]
    if not any(boxes):
        return _math(tex, size)
    parts = []
    for k, (s, b) in enumerate(zip(sides, boxes)):
        if k:
            parts.append(_operator("=", size))
        if b is not None or s.strip():
            parts.append(b if b is not None else _math(s.strip(), size))
    return _join(parts)


@lru_cache(maxsize=4000)
def _cell(tex: str, size: float) -> Box:
    tex = tex.strip()
    if not tex:
        return Box(QtGui.QPainterPath(), 0.0, 0.7 * size, 0.0)
    if len(tex) > 3 and _NUMBER.fullmatch(tex):
        return _digits(tex, size)
    return layout(tex, size) if "\\begin" in tex else _plain(tex, size)


def _cut(tex: str, sign: str):
    """The parts between the signs (& or two backslashes) that are not inside a matrix."""
    depth, at, out = 0, 0, []
    for m in re.finditer(r"\\begin|\\end|\\\\|&", tex):
        s = m.group()
        depth += (s == "\\begin") - (s == "\\end")
        if s == sign and depth == 0:
            out.append(tex[at:m.start()])
            at = m.end()
    return out + [tex[at:]]


def _table(kind: str, body: str, size: float) -> Box:
    rows = [[_cell(c, size) for c in _cut(r, "&")] for r in _cut(body.strip(), "\\\\") if r.strip()]
    n = max(len(r) for r in rows)
    empty = Box(QtGui.QPainterPath(), 0.0, 0.0, 0.0)
    rows = [r + [empty] * (n - len(r)) for r in rows]
    wide = [max(r[j].width for r in rows) for j in range(n)]
    raw = [r.split("&") for r in re.split(r"\\\\", body.strip()) if r.strip()]
    number = [all(len(r) > j and _NUMBER.fullmatch(r[j].strip()) for r in raw) for j in range(n)]
    aligned = kind == "aligned"
    gap, line = (0.25 if aligned else 1.0) * size, (0.55 if aligned else 0.45) * size
    left = 0.0 if aligned else 0.55 * size
    p, y = QtGui.QPainterPath(), 0.0
    p.setFillRule(QtCore.Qt.WindingFill)
    for r in rows:
        up = max(max(b.up for b in r), 0.68 * size)
        down = max(max(b.down for b in r), 0.12 * size)
        y += up
        x = left
        for j, b in enumerate(r):
            free = wide[j] - b.width
            shift = (free if j % 2 == 0 else 0.0) if aligned else free if number[j] else 0.5 * free
            p.addPath(b.path.translated(x + shift, y))
            x += wide[j] + gap
        y += down + line
    h, w = y - line, left + sum(wide) + gap * (n - 1) + left
    axis = 0.25 * size                                      # height of the middle of an equals sign
    p = p.translated(0.0, -0.5 * h - axis)
    up, down = 0.5 * h + axis, 0.5 * h - axis
    if not aligned:
        t, e, a, b = 0.075 * size, 0.28 * size, -up - 0.12 * size, down + 0.12 * size
        for s, x in ((1, 0.0), (-1, w)):
            q = QtGui.QPainterPath()
            q.setFillRule(QtCore.Qt.WindingFill)
            if kind == "bmatrix":
                for rect in ((x, a, s * t, b - a), (x, a, s * e, t), (x, b - t, s * e, t)):
                    q.addRect(QtCore.QRectF(*rect).normalized())
            else:
                c = x + s * e
                q.moveTo(c, a)
                q.quadTo(x - s * 0.1 * size, 0.5 * (a + b), c, b)
                q.quadTo(x - s * 0.1 * size + s * 1.6 * t, 0.5 * (a + b), c, a)
            p.addPath(q)
        up, down = -a, b
    return Box(p, w, up, down)


@lru_cache(maxsize=2000)
def layout(tex: str, size: float = SIZE) -> Box:
    """The outlines of a formula that may hold matrices and aligned lines."""
    parts, at = [], 0
    for m in _ENV.finditer(tex):
        if tex[at:m.start()].strip():
            parts.append(_plain(tex[at:m.start()].strip(), size))
        parts.append(_table(m.group(1), m.group(2), size))
        at = m.end()
    if tex[at:].strip():
        parts.append(_plain(tex[at:].strip(), size))
    return _join(parts, 0.3 * size)


def image(tex: str, color, size: float = SIZE, dpr: float = 2.0, scale: float = 1.0, middle: float | None = None) -> QtGui.QImage:
    """The formula in one colour on a clear ground. `middle`: pad it so that this height above the baseline is its centre."""
    b = layout(tex, size)
    up, down = _frame(b, middle)
    w, h = max(1.0, b.width + 2.0) * scale, max(1.0, up + down) * scale
    im = QtGui.QImage(int(np.ceil(w * dpr)), int(np.ceil(h * dpr)), QtGui.QImage.Format_ARGB32_Premultiplied)
    im.fill(QtCore.Qt.transparent)
    q = QtGui.QPainter(im)
    q.setRenderHint(QtGui.QPainter.Antialiasing)
    q.scale(dpr * scale, dpr * scale)
    q.translate(1.0, up)
    q.setBrush(QtGui.QColor(color))
    q.setPen(QtGui.QPen(QtGui.QColor(color), 0.22))         # keeps the thin strokes visible on a dark ground
    q.drawPath(b.path)
    q.end()
    im.setDevicePixelRatio(dpr)
    return im


def _frame(b: Box, middle):
    up, down = b.up + 1.0, b.down + 1.0
    if middle is not None:
        half = max(up - middle, down + middle)
        up, down = half + middle, half - middle
    return up, down


# ------------------------------------------------------------------ text with formulas
_SECTION = re.compile(r"<sec( more)?>(.*?)</sec>", re.S)


_DIAGRAM = re.compile(r"<diagram>(\w+)</diagram>")          # a picture of diagrams.py


def section(title: str, more=False) -> str:
    """The title of a section. With `more` the section, up to the next title, is shown after a click on it."""
    return f"<sec{' more' if more else ''}>{title}</sec>"


class MathView(QtWidgets.QTextBrowser):
    """HTML with $inline$ and $$display$$ formulas in LaTeX, and sections to unfold. With lazy, the text is typeset only when it can be seen."""

    folds = QtCore.Signal()                                # a section was opened or closed

    def __init__(self, parent=None, margin=14, lazy=False):
        super().__init__(parent)
        self._lazy, self._late = lazy, False
        self.setOpenLinks(False)
        self.anchorClicked.connect(self._link)
        self._open: set[str] = set()                           # titles of the sections that are unfolded; they stay so when the numbers change
        self._tex, self._source, self._width, self._count = {}, "", 0, 0
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOn)      # the width must not depend on the length of the text
        self.document().setDocumentMargin(margin)

    def set_math(self, source: str):
        """Show the text; the place in it is kept when it is set again."""
        self._late = self._lazy and not self.isVisible()
        if self._late:
            self._source = source
            return
        self._source, at = source, self.verticalScrollBar().value()
        self._tex, self._width = {}, self.viewport().width()
        self.setHtml(typeset(self._sections(source), self._add, max(240, self._width - 34)))
        self.verticalScrollBar().setValue(at)

    def _sections(self, source):
        """The text with the titles of its sections; of the folded ones only the title is left."""
        from .theme import THEMES, current_theme
        accent = THEMES[current_theme()]["accent"]
        first, *rest = _SECTION.split(source)
        out, self._titles = [first], []
        for more, title, body in zip(rest[::3], rest[1::3], rest[2::3]):
            seen = not more or title in self._open
            name = f"<b>{title}</b>"
            if more:
                name = f"<a href='fold:{len(self._titles)}' style='color:{accent}; text-decoration:none;'>{'▾' if seen else '▸'}&nbsp; {title}</a>"
                self._titles.append(title)
            out.append(f"<p style='margin:{8 if more else 18}px 0 4px 0; color:{accent}; font-size:{13 if more else 14}px;'>{name}</p>" + (body if seen else ""))
        w, room = 420, self._width - 34                    # the diagrams are drawn for this width and made smaller if they do not fit
        k = min(1.0, max(200, room) / w)
        return _DIAGRAM.sub(lambda m: f"<p style='margin:4px 0 6px 0;'><img src='diagram:{m.group(1)}' width='{w * k:.0f}' height='{200 * k:.0f}'></p>", "".join(out))

    def _link(self, url):
        if url.scheme() == "fold":
            self._open ^= {self._titles[int(url.path())]}
            self.set_math(self._source)
            self.folds.emit()
        elif url.scheme() in ("http", "https"):
            QtGui.QDesktopServices.openUrl(url)

    def unfold(self, on=True):
        """Show or hide all the folded sections."""
        self._open = {t for more, t in _SECTION.findall(self._source) if more} if on else set()
        self.set_math(self._source)
        self.folds.emit()

    def folded(self):
        """True while a section is hidden."""
        return any(more and t not in self._open for more, t in _SECTION.findall(self._source))

    def source(self):
        return self._source

    def _add(self, tex, size, scale, middle):
        self._count += 1                                   # never the same address twice: Qt keeps the pictures
        self._tex[self._count] = (tex, size, scale, middle)
        return f"tex:{self._count}"

    def loadResource(self, kind, url):
        if url.scheme() == "tex":
            from .theme import THEMES, current_theme
            tex, size, scale, middle = self._tex[int(url.path())]
            return image(tex, THEMES[current_theme()]["text"], size, max(2.0, self.devicePixelRatioF()), scale, middle)
        if url.scheme() == "diagram":
            from . import diagrams
            from .theme import THEMES, current_theme
            return diagrams.image(url.path(), THEMES[current_theme()], max(2.0, self.devicePixelRatioF()))
        return super().loadResource(kind, url)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QtCore.QTimer.singleShot(0, self._fit)

    def showEvent(self, e):
        super().showEvent(e)
        if self._late:
            QtCore.QTimer.singleShot(0, lambda: self.set_math(self._source))

    def _fit(self):
        if self._source and not self._late and self.viewport().width() != self._width:      # wide formulas are made smaller to fit
            self.set_math(self._source)


class LiveText(QtCore.QObject):
    """The part of a page's theory that follows its inputs. The page sets it like a MathView; the Theory panel shows it.

    `lesson`: the panel opens by itself where this text belongs, because the pictures are not clear without it."""
    changed = QtCore.Signal()

    def __init__(self, parent=None, lesson=False, diagram=None):
        super().__init__(parent)
        self.first = lesson                                # before the general equations of the page
        self._source, self.lesson, self.diagram = "", lesson, diagram      # diagram: instead of the one of the page
        self.title = ""                                    # a section of its own, above the general equations

    def set_math(self, source):
        """The text, or a function that writes it: it is called when the text is looked at for the first time."""
        if callable(source) or source != self._source:
            self._source = source
            self.changed.emit()

    def source(self):
        if callable(self._source):
            self._source = self._source()
        return self._source

    def toPlainText(self):
        """The words, without the formulas."""
        t = re.sub(r"<[^>]*>", " ", _MATH.sub(" ", self.source()))
        return _html.unescape(re.sub(r"\s+", " ", t)).strip()


class MathLabel(MathView):
    """A few lines with formulas, without frame or scroll bar: as tall as the text."""

    def __init__(self, parent=None):
        super().__init__(parent, margin=2, lazy=True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setStyleSheet("background: transparent; border: none;")
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.document().documentLayout().documentSizeChanged.connect(lambda s: self.setFixedHeight(int(s.height()) + 6))


# ------------------------------------------------------------------ long equations in a narrow column
_WHOLE = re.compile(r"\\begin\{aligned\}((?:(?!\\begin\{aligned\}).)*)\\end\{aligned\}", re.S)


def _terms(side: str):
    """A sum of products of numbers in two pieces, the second with the last product only; one piece if it is anything else."""
    cuts = [m.start() for m in re.finditer(r"(?<=[\d)])[+-](?=\d)", side)]
    return [side[:cuts[-1]], side[cuts[-1]:]] if cuts and "\\cdot" in side and not re.search(r"\\(?!cdot|times)", side) else [side]


def _breaks(sides, size, width, left):
    """Where the lines of one equation end: (side, piece) that begin a new line."""
    out, line, start = [], "", 0.0
    for k, side in enumerate(sides):
        whole = line + "=" + side
        if line and start + layout(whole, size).width > width:
            out.append((k, 0))
            whole = "=" + side
        pieces = _terms(side)
        if len(pieces) == 2 and left + layout("=" + side, size).width > width:
            out.append((k, 1))
            whole = _INDENT + pieces[1]
        line, start = whole, left
    return out


_NEXT = re.compile(r"\\qquad(?!\\Rightarrow)|(?<=,)\\quad(?![a-zA-Z])|\\q?quad(?=\\Rightarrow)")       # where another equation begins


def broken(tex: str, size: float, width: float) -> str:
    """The same equation on more lines, broken at its equals signs, if one line does not fit into the width."""
    if layout(tex, size).width <= width / 0.85:                    # a little smaller is better than another line
        return tex
    m = _WHOLE.fullmatch(tex)
    rows = [r for r in _cut(m.group(1), "\\\\") if r.strip()] if m else [tex]
    if not m and ("\\begin{aligned}" in tex or tex.count("\\begin") != tex.count("\\end")):
        return tex
    if m and any(len(_cut(r, "&")) != 2 or not _cut(r, "&")[1].lstrip().startswith("=") for r in rows):
        return tex
    split = []
    for r in rows:
        for q in _NEXT.split("".join(_cut(r, "&")) if m else r):
            if q.strip():
                name, *sides = _sides(q)
                split.append((name, sides))
    left = max(layout(n, size).width if n.strip() else 0.0 for n, _ in split) + 0.25 * size
    widest, out = {}, []
    for n, sides in split:                                         # lines of the same form are broken at the same places
        w = layout("=".join([n, *sides]), size).width
        if w > widest.get(len(sides), (0.0,))[0]:
            widest[len(sides)] = (w, sides)
    places = {k: _breaks(s, size, width, left) for k, (_, s) in widest.items()}
    for name, sides in split:
        line, first = "", True
        for k, side in enumerate(sides):
            pieces = _terms(side) if (k, 1) in places[len(sides)] else [side]
            if (k, 0) in places[len(sides)]:
                out.append(f"{name if first else ''}&{line}")
                line, first = "", False
            line += "=" + pieces[0]
            if len(pieces) == 2:
                out.append(f"{name if first else ''}&{line}")
                line, first = _INDENT + pieces[1], False
        out.append(f"{name if first else ''}&{line}")
    new = r"\begin{aligned}" + r"\\".join(out) + r"\end{aligned}"
    return new if layout(new, size).width < layout(tex, size).width else tex


_MATH_END = re.compile(r"(?<!\$)\$([.,;:)])")                  # the comma after a formula goes into its picture, or it could begin the next line
_MATH = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$", re.S)


def typeset(source: str, add, width: float, size: float = SIZE) -> str:
    """HTML in which every formula is a picture. add(tex, size, scale, middle) returns the address of the picture."""
    def one(m):
        display = m.group(1) is not None
        tex = _html.unescape((m.group(1) or m.group(2)).strip())
        if display:
            tex = tex.replace(r"\frac", r"\dfrac")
        s = size if display else size - 1.0
        if display:
            tex = broken(tex, s, width - 14.0)
        b = layout(tex, s)
        middle = None if display else MIDDLE * s
        up, down = _frame(b, middle)
        k = min(1.0, (width - 12.0) / (b.width + 2.0))
        w, h = (b.width + 2.0) * k, (up + down) * k
        tag = f"<img src='{add(tex, s, k, middle)}' width='{w:.0f}' height='{h:.0f}'"
        if display:
            return f"<table cellspacing='0' cellpadding='0'><tr><td style='padding:5px 0 7px 10px;'>{tag}></td></tr></table>"
        return tag + " style='vertical-align:middle;'>"
    return _MATH.sub(one, _MATH_END.sub(r"{\1}$", source))
