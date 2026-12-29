"""Reproduce a paper: background, equations, steps, and the paper's numbers next to Halo's.

The texts, equations and computations are in `halo.papers`, the published values in `halo.checks`.
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ..papers import PAPERS
from .checks_info import fill_rows, new_table
from .common import Page, _button, _esc_amp
from .exercises import _combo
from .tex import MathView
from .theme import THEMES, current_theme
from .views import pen, plot2d

COLORS = {0: (90, 170, 255), 1: (255, 176, 84), 2: (110, 214, 140), "unstable": (255, 105, 95), "stable": (90, 170, 255), "path": (255, 205, 80),
          "published": (110, 225, 230), "muted": (150, 160, 178), "earth": (80, 150, 255), "moon": (200, 205, 215), "jupiter": (224, 184, 133)}


# ---- the example of the paper on the page that computes it
def _klmr(p):
    p.run_klmr_preset()


def _ross(p):
    p.preset_cb.setCurrentIndex(p.preset_cb.findData("ross_31"))
    p.load_ross_preset()


def _campagnola(p):
    _combo(p.planet, "Jupiter")
    _combo(p.moon, "Europa")
    _combo(p.method, "Endgame (leveraging)")
    p.vinf.setValue(1.8)
    p.alt_min.setValue(100.0)
    p.run()


def _zimovan(p):
    from .exercises import _nrho
    _nrho(p, 3.04665)


def _broucke(p):
    _combo(p.system, "earth-moon")
    _combo(p.point, "L1")
    _combo(p.kind, "lyapunov")
    p.compute_family()


SETUP = dict(klmr=_klmr, ross=_ross, campagnola=_campagnola, zimovan=_zimovan, broucke=_broucke)


# ---- the text
def paper_html(p):
    t = THEMES[current_theme()]
    head = f"<p style='margin:16px 0 4px 0; color:{t['accent']};'><b>{{}}</b></p>"
    par = "<p style='margin:0 0 8px 0; line-height:20px;'>{}</p>"
    where = f"<a style='color:{t['accent']};' href='{p.url}'>{p.where}</a>" if p.url else p.where
    out = [f"<p style='margin:0 0 3px 0; font-size:16px;'><b>{p.title}</b></p>",
           f"<p style='margin:0 0 4px 0; color:{t['text_dim']};'>{p.authors}. {where}</p>",
           head.format("The question"), par.format(p.question), head.format("Background")]
    out += [par.format(b) for b in p.background]
    out.append(head.format("Equations"))
    out.append(f"<p style='margin:0 0 6px 0; color:{t['text_dim']};'>The numbers are those of the paper.</p>")
    for e in p.equations:
        number = f"<td align='right' valign='middle' style='padding-left:24px; color:{t['text_dim']};'>({e.number})</td>" if e.number else ""
        out.append(f"<p style='margin:6px 0 0 0;'>{e.what}</p><table width='100%' cellspacing='0' cellpadding='0'><tr>"
                   f"<td>$${e.tex.strip('$')}$$</td>{number}</tr></table>")
    out.append("<p style='margin:8px 0 3px 0;'>Symbols</p><table cellspacing='0' cellpadding='2'>")
    out += [f"<tr><td style='padding-right:12px;'><b>{a}</b></td><td>{b}</td></tr>" for a, b in p.symbols]
    out += ["</table>", head.format("How the numbers are computed"), "<ol style='margin:0 0 4px 18px;'>"]
    out += [f"<li style='margin-bottom:6px; line-height:20px;'>{s}</li>" for s in p.steps]
    out += ["</ol>", head.format("The figure"), par.format(p.figure), head.format("Go further"), "<ul style='margin:0 0 4px 18px;'>"]
    out += [f"<li style='margin-bottom:6px; line-height:20px;'>{s}</li>" for s in p.further] + ["</ul>"]
    return "".join(out).replace(" < ", " &lt; ")


def draw(plot, spec):
    """One plot of halo.papers in a plot widget."""
    pi = plot.getPlotItem()
    pi.clear()
    if pi.legend is not None:
        pi.legend.clear()
    pi.setTitle(spec["title"], size="10pt")
    pi.setLabel("bottom", spec["xlabel"])
    pi.setLabel("left", spec["ylabel"])
    plot.setAspectLocked(bool(spec["equal"]))
    ticks = spec.get("ticks")
    pi.getAxis("left").setTicks([list(enumerate(ticks))] if ticks else None)
    pi.invertY(bool(ticks))
    for q in spec["lines"]:
        plot.plot(q["x"], q["y"], pen=pen(COLORS[q["color"]], q["width"], "dash" if q["dash"] else None), name=q["name"] or None)
    for q in spec["points"]:
        c = COLORS[q["color"]]
        ring = q["symbol"] == "ring"                       # a printed value, drawn around the computed one
        plot.plot(q["x"], q["y"], pen=None, symbol="o" if ring else q["symbol"], symbolSize=q["size"], symbolPen=pen(c, 1.6 if ring else 1.0),
                  symbolBrush=None if ring else QtGui.QColor(*c), name=q["name"] or None)
    for x, y, s in spec["texts"]:
        import pyqtgraph as pg
        w = pg.TextItem(s, color=pg.getConfigOption("foreground"), anchor=(0.5, 0.5), fill=pg.mkBrush(*pg.getConfigOption("background"), 220))
        w.setPos(x, y)
        plot.addItem(w)
    pi.enableAutoRange()
    if ticks:
        pi.setYRange(-0.7, len(ticks) - 0.3, padding=0)


class PapersPage(Page):
    FLOATING = False
    title = "Reproduce a paper"
    summary = "Explore five papers through equations, worked examples and interactive figures."

    def __init__(self, win):
        super().__init__(win, controls_width=(240, 300))
        self.result, self._done = None, {}
        self.list = QtWidgets.QListWidget()
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.list.setMinimumHeight(300)
        for p in PAPERS.values():
            it = QtWidgets.QListWidgetItem(p.short)
            it.setToolTip(p.title)
            it.setData(QtCore.Qt.UserRole, p.key)
            it.setSizeHint(QtCore.QSize(0, 34))
            self.list.addItem(it)
        self.list.currentRowChanged.connect(self._changed)
        self.b_run = _button("Compute it again", primary=True)
        self.b_run.clicked.connect(self.compute)
        self.b_open = _button("Open")
        self.b_open.clicked.connect(self.open_page)
        self.form.addWidget(self.list)
        self.form.addWidget(self.b_run)
        self.form.addWidget(self.b_open)
        self.finish()

        self.text = MathView()
        self.plots = [plot2d(), plot2d()]
        for q in self.plots:
            q.addLegend(offset=(-8, 8), labelTextSize="8pt", brush=(14, 18, 25, 170))
        figs = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        for q in self.plots:
            figs.addWidget(q)
        top = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        top.addWidget(self.text)
        top.addWidget(figs)
        top.setSizes([460, 440])
        self.comparison = low = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(low)
        v.setContentsMargins(6, 4, 6, 2)
        v.setSpacing(3)
        self.state = QtWidgets.QLabel()
        self.state.setObjectName("section")
        self.state.setWordWrap(True)
        v.addWidget(self.state)
        self.table = new_table()
        v.addWidget(self.table, 1)
        body = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        body.addWidget(top)
        body.addWidget(low)
        body.setStretchFactor(0, 1)
        body.setSizes([590, 210])
        self.tabs.addTab(body, "Paper")
        self.tabs.tabBar().hide()
        self.list.setCurrentRow(0)

    # ---- choice
    def paper(self):
        return PAPERS[self.list.currentItem().data(QtCore.Qt.UserRole)]

    def show_paper(self, key):
        self.list.setCurrentRow(list(PAPERS).index(key))

    def selection(self):
        return self.paper().key

    def restore_selection(self, value):
        if value in PAPERS:
            self.show_paper(value)

    def theme_changed(self):
        self._show_text()
        if self.result:
            self._draw()

    def _changed(self, *_):
        p = self.paper()
        self.comparison.setVisible(bool(p.checks))
        self.result = self._done.get(p.key)
        self._show_text()
        from .registry import page_classes
        title = next(c.title for _g, cs in page_classes() for c in cs if c.__name__ == p.page)
        self.b_open.setText(_esc_amp(f"Open it in {title}"))
        self.b_open.setToolTip(p.page_note)
        if self.result:
            self._draw()
            return
        self.table.setRowCount(0)
        self.state.setText("")
        for q in self.plots:
            q.getPlotItem().clear()
            q.getPlotItem().setTitle("")
        if self.isVisible():
            self.compute()

    def _show_text(self):
        self._theme = current_theme()
        self.text.set_math(paper_html(self.paper()))

    def showEvent(self, e):
        super().showEvent(e)
        QtCore.QTimer.singleShot(0, self._shown)

    def _shown(self):
        self._show_text()                               # width of the panel and theme are known now
        if self.result is None and not self.win.jobs.busy:
            self.compute()

    # ---- computation
    def compute(self):
        self.state.setText("Computing…")
        self.run("paper_job", self.computed, key=self.paper().key)

    def computed(self, r):
        self._done[r["key"]] = r
        if r["key"] == self.paper().key:
            self.result = r
            self._draw()

    def _draw(self):
        r = self.result
        for i, q in enumerate(self.plots):
            q.setVisible(i < len(r["plots"]))
            if i < len(r["plots"]):
                draw(q, r["plots"][i])
        if not r["rows"]:
            self.table.setRowCount(0)
            self.state.clear()
            return
        self.state.setText("The values of the paper, next to those of Halo. " + fill_rows(self.table, r["rows"]))

    def open_page(self):
        p = self.paper()
        page = self.win.page[p.page]
        self.win.show_page(page)
        SETUP[p.key](page)
