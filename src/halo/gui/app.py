"""Halo: desktop application (PySide6 + pyqtgraph).

    halo-gui            (or: python -m halo.gui)

One sidebar lists the pages (registry.GROUPS); one bar above the page holds its
title and the actions that work on every page. Computations run in a worker
process (halo.gui.worker), so the window stays responsive.
"""
from __future__ import annotations

import html
import os
import re
import sys
import time
from pathlib import Path

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .. import workflows as S
from .common import NAMES, SYSTEMS, Page, nm, system_label  # noqa: F401 (re-exported)
from .registry import GROUPS, PAGE_ALIASES, page_classes  # noqa: F401
from .tex import MathView
from .theme import THEMES, apply_theme, build_stylesheet
from .worker import JobServer

# ================================================================ window
STYLE = build_stylesheet("dark")


PAGE_WORDS = {                                                     # what else a page is found by with ⌘K
    "CR3BPPage": "halo lyapunov vertical axial distant retrograde dro nrho near-rectilinear butterfly family stability floquet station-keeping tori "
                 "quasi-periodic libration lagrange three-body cr3bp",
    "TransferPage": "transfer lambert porkchop launch window flyby gravity assist b-plane low thrust deep-space manoeuvre",
    "MoonToursPage": "tisserand endgame leveraging resonance flyby europa ganymede titan",
    "LaunchVehiclePage": "launch vehicle payload c3 fairing azimuth",
    "ConnectionsPage": "heteroclinic homoclinic",
    "PoincarePage": "poincare section surface map chaos island resonance resonant periapsis manifold",
    "SolarSystemAtlasPage": "comet oterma resonance",
    "FramesPage": "synodic euler angles quaternion dcm",
    "IntegratorsPage": "symplectic runge-kutta leapfrog",
    "BurnSearchPage": "optimisation optimization optimise burn manoeuvre maneuver delta-v gradient descent newton differential evolution esa godot",
    "CorrectionPage": "newton multiple shooting continuation state transition matrix",
    "ManifoldStepsPage": "monodromy eigenvectors tube",
    "OrbitTransferPage": "transfer to halo nrho gateway",
    "OwnTrajectoryPage": "oem csv gmat file import",
    "ModelFidelityPage": "ephemeris de440 elliptic bicircular",
    "OrbitBasicsPage": "elements tle ground track eclipse j2 kepler manoeuvre",
}


class _LazyPageMap(dict):
    """Dict-like mapping ``class_name -> Page`` that constructs pages on first access."""

    def __init__(self, win):
        super().__init__()
        self._win = win

    def __contains__(self, key):
        return key in self._win._page_idx

    def __getitem__(self, key):
        if key not in self._win._page_idx:
            raise KeyError(key)
        return self._win._ensure_page(self._win._page_idx[key])

    def get(self, key, default=None):
        if key not in self._win._page_idx:
            return default
        return self._win._ensure_page(self._win._page_idx[key])

    def keys(self):
        return self._win._page_idx.keys()

    def __iter__(self):
        return iter(self._win._page_idx)

    def __len__(self):
        return len(self._win._page_idx)

    def items(self):
        return [(k, self[k]) for k in self._win._page_idx]

    def values(self):
        return [self[k] for k in self._win._page_idx]


class _LazyPageList:
    """Sequence view over all pages; indexing/iteration materializes lazily."""

    def __init__(self, win):
        self._win = win

    def __len__(self):
        return len(self._win._page_specs)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self._win._ensure_page(i) for i in range(*idx.indices(len(self)))]
        if idx < 0:
            idx += len(self)
        return self._win._ensure_page(idx)

    def __iter__(self):
        for i in range(len(self)):
            yield self._win._ensure_page(i)

    def __contains__(self, item):
        return any(p is item for p in self._win._page_inst)

    def index(self, item):
        return self._win.index_of_page(item)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Halo")
        self.resize(1360, 840)
        self.bodies = S.BodySet()
        self.targets = {}
        self.mission = {}
        self.jobs = JobServer()
        self._cb = {}
        central = QtWidgets.QWidget()
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- the sidebar: the only navigation
        self.nav = QtWidgets.QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setFixedWidth(192)
        self.nav.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        root.addWidget(self.nav)

        # ---- the bar above the page: its title and the actions every page has
        side = QtWidgets.QWidget()
        col_v = QtWidgets.QVBoxLayout(side)
        col_v.setContentsMargins(0, 0, 0, 0)
        col_v.setSpacing(0)
        bar = QtWidgets.QFrame()
        bar.setObjectName("page_bar")
        bh = QtWidgets.QHBoxLayout(bar)
        bh.setContentsMargins(14, 6, 10, 6)
        bh.setSpacing(6)
        self.page_title = QtWidgets.QLabel("")
        self.page_title.setObjectName("page_title")
        bh.addWidget(self.page_title)
        self.page_hint = QtWidgets.QLabel("")
        self.page_hint.setObjectName("hint")
        bh.addWidget(self.page_hint, 1)
        self.bar_btn = {}
        for key, text, tip, fn in (
                ("run", "Run", "Run this page's calculation (⌘↩)", self.run_primary),
                ("vary", "Vary…", "Vary one input over a range and see how the result changes", self.open_vary),
                ("code", "Code", "Python and MATLAB code for what is on screen (⇧⌘C)", self.open_code),
                ("theory", "Theory", "The equations behind this page, and how to use it (F1)", self.toggle_theory),
                ("check", "Checks", "What this page's results have been compared with", self.show_checks),
                ("inputs", "Inputs", "Show or hide the inputs (⌘B)", self.toggle_inputs)):
            b = QtWidgets.QPushButton(text)
            b.setObjectName("bar_button")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: f())
            bh.addWidget(b)
            self.bar_btn[key] = b
        self.bar_btn["theory"].setCheckable(True)
        col_v.addWidget(bar)
        self.stack = QtWidgets.QStackedWidget()
        col_v.addWidget(self.stack, 1)
        root.addWidget(side, 1)
        self.setCentralWidget(central)

        self._page_specs = []              # [(group, cls, nav_row)]
        self._page_inst = []               # [Page | None]
        self._page_idx = {}                # cls.__name__ -> idx
        self._row_of = {}                  # page -> nav row
        for group, classes in page_classes():
            if group:
                head = QtWidgets.QListWidgetItem(group)
                head.setFlags(QtCore.Qt.NoItemFlags)
                self.nav.addItem(head)
                name = QtWidgets.QLabel(group)                 # over the item, larger than the names of the pages
                name.setObjectName("nav_head")                 # its colours are in theme.py; the font is set here, because
                name.setStyleSheet("font-size: 14px; font-weight: 700; padding: 9px 0 1px 0;")      # the height follows from it
                self.nav.setItemWidget(head, name)
                name.ensurePolished()
                head.setSizeHint(QtCore.QSize(160, name.sizeHint().height() + 10))                  # 10: the padding of an item
            for cls in classes:
                idx = len(self._page_specs)
                self.stack.addWidget(QtWidgets.QWidget())
                it = QtWidgets.QListWidgetItem(cls.title)
                it.setData(QtCore.Qt.UserRole, idx)
                it.setToolTip(getattr(cls, "summary", "") or cls.title)
                self.nav.addItem(it)
                self._page_specs.append((group, cls, self.nav.count() - 1))
                self._page_inst.append(None)
                self._page_idx[cls.__name__] = idx
        self.pages = _LazyPageList(self)
        self.page = _LazyPageMap(self)
        self.nav.currentRowChanged.connect(self._nav_changed)
        self.show_page(0)
        # session file path (set by Open / Save Session As)
        self._session_path = None
        from . import session as _session
        self._fresh_state = _session.collect(self)
        self._build_menu()
        # log and status
        self.logw = QtWidgets.QPlainTextEdit()
        self.logw.setReadOnly(True)
        self.logw.setMaximumBlockCount(2000)
        dock = QtWidgets.QDockWidget("Log", self)
        dock.setObjectName("log_dock")
        logbox = QtWidgets.QWidget()
        lb = QtWidgets.QVBoxLayout(logbox)
        lb.setContentsMargins(4, 0, 4, 2)
        lb.setSpacing(2)
        lbar = QtWidgets.QHBoxLayout()
        self.log_errors_only = QtWidgets.QCheckBox("Errors only")
        self.log_errors_only.toggled.connect(self._refill_log)
        b_copy, b_clear = QtWidgets.QPushButton("Copy"), QtWidgets.QPushButton("Clear")
        b_copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText("\n".join(m for _, m in self._log_lines)))
        b_clear.clicked.connect(self._clear_log)
        lbar.addWidget(self.log_errors_only)
        lbar.addStretch(1)
        lbar.addWidget(b_copy)
        lbar.addWidget(b_clear)
        lb.addLayout(lbar)
        lb.addWidget(self.logw, 1)
        self._log_lines = []
        dock.setWidget(logbox)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetClosable | QtWidgets.QDockWidget.DockWidgetMovable)
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dock)
        self.resizeDocks([dock], [90], QtCore.Qt.Vertical)
        dock.hide()  # Clean bottom area by default; open via View -> Log or Console button
        self.status = QtWidgets.QLabel("Ready")
        self.bar = QtWidgets.QProgressBar()
        self.bar.setMaximumWidth(160)
        self.bar.setRange(0, 0)
        self.bar.hide()
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.hide()
        self.cancel_btn.clicked.connect(self.cancel)
        sb = self.statusBar()
        sb.addWidget(self.status, 1)
        self.elapsed = QtWidgets.QLabel("")
        self.elapsed.setObjectName("hint")
        sb.addPermanentWidget(self.elapsed)
        self.utc_clock = QtWidgets.QLabel("")
        self.utc_clock.setObjectName("hint")
        sb.addPermanentWidget(self.utc_clock)
        self._clock_timer = QtCore.QTimer(self)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start(1000)
        self._tick_clock()
        sb.addPermanentWidget(self.bar)
        sb.addPermanentWidget(self.cancel_btn)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(50)
        self.log("Halo ready. Computations run in a background process; the window stays responsive.")
        # Python console (⌘J): the code of a page can be run and edited there
        from .script_console import PythonConsoleDock
        self.console_dock = PythonConsoleDock(self)
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, self.console_dock)
        self.tabifyDockWidget(dock, self.console_dock)
        self.console_dock.hide()
        self._meta = {}                    # job id -> (name, kw, page, callback name, start time)
        self._seq = 0
        self._running = None
        self.units_dimensional = False
        self._log_dock = dock
        self._build_menu2()
        # autosave every two minutes and on close; the Start page offers to resume it
        from . import session as _ses
        self._autosave_at_start = _ses.AUTOSAVE if _ses.AUTOSAVE.is_file() else None
        self.autosave_timer = QtCore.QTimer(self)
        self.autosave_timer.timeout.connect(lambda: _ses.autosave(self))
        self.autosave_timer.start(120_000)
        self.restore_window_state()
        self.setAcceptDrops(True)
        if not os.environ.get("HALO_NO_WINDOW_STATE") and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            QtCore.QTimer.singleShot(350, self._check_spice_kernels_gui)

    def _check_spice_kernels_gui(self):
        """Show a clean graphical bootstrap dialog if essential SPICE kernels are missing."""
        try:
            from .. import spice as _sp
            kdir = _sp.KERNEL_DIR
            missing = [f for f in _sp.DEFAULT_KERNELS if not _sp.kernel_path(f).is_file()]
            if not missing:
                return
            ans = QtWidgets.QMessageBox.question(
                self, "Ephemeris files",
                "Halo needs three files of planetary ephemerides and constants from NASA's NAIF (" + ", ".join(missing)
                + "; 32 MB in all).\n\nDownload them now?", QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return
            dlg = QtWidgets.QProgressDialog("", "Cancel", 0, 100, self)
            dlg.setWindowTitle("Downloading the ephemeris files")
            dlg.setWindowModality(QtCore.Qt.WindowModal)
            dlg.setMinimumDuration(0)
            from ..cli import fetch_kernels

            def progress(name, done, total):
                dlg.setLabelText(f"{name}, {done / 1e6:.1f} of {total / 1e6:.1f} MB")
                dlg.setValue(min(99, int(100 * done / total)) if total else 0)
                QtWidgets.QApplication.processEvents()
                return not dlg.wasCanceled()
            try:
                fetch_kernels(missing, kdir, progress)
            except Exception as exc:  # noqa: BLE001
                dlg.close()
                QtWidgets.QMessageBox.warning(self, "Ephemeris files", f"The download did not work: {exc}\n\nHalo asks again the next time "
                                              "it starts. From a terminal: halo kernels fetch")
                return
            dlg.close()
            self.log(f"downloaded SPICE kernels into {kdir}")
        except Exception as exc:  # noqa: BLE001
            self.log(f"kernel setup skipped: {exc}")

    def add_target(self, text, tg):
        """Register a small body (or planet) under the name the user typed."""
        self.targets[text.strip().lower()] = tg
        if tg.small is not None:
            NAMES.setdefault(tg.key, text.strip())
            self.bodies.add(tg)

    def _ensure_page(self, idx: int):
        p = self._page_inst[idx]
        if p is None:
            _grp, cls, nav_row = self._page_specs[idx]
            p = cls(self)
            p.arrange()
            self._page_inst[idx] = p
            self._row_of[p] = nav_row
            old = self.stack.widget(idx)
            was_cur = (self.stack.currentIndex() == idx)
            self.stack.insertWidget(idx, p)
            if old is not None:
                self.stack.removeWidget(old)
                old.deleteLater()
            if was_cur:
                self.stack.setCurrentIndex(idx)
            self._attach_page_guide(p, cls)
            if getattr(self, "units_dimensional", False):
                self.apply_units(p)
            fresh = getattr(self, "_fresh_state", None)
            if isinstance(fresh, dict) and cls.__name__ not in fresh.get("pages", {}):
                from . import session as _ses
                fresh.setdefault("pages", {})[cls.__name__] = _ses.collect_page_state(p)
        return p

    def loaded_pages(self):
        return [p for p in self._page_inst if p is not None]

    def index_of_page(self, page) -> int:
        for i, p in enumerate(self._page_inst):
            if p is page:
                return i
        raise ValueError(f"page not found: {page!r}")

    def _tick_clock(self):
        if hasattr(self, "utc_clock"):
            self.utc_clock.setText(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))

    def show_page(self, page):
        if isinstance(page, int):
            page = self._ensure_page(page)
        elif isinstance(page, str):
            target = PAGE_ALIASES.get(page, page)
            page = self.page[target]
        self.nav.setCurrentRow(self._row_of[page])

    def _attach_page_guide(self, p: Page, cls):
        """The theory drawer of a page, shown from the bar (Theory, F1)."""
        from .theory import THEORY, TheoryDrawer
        p.drawer = None
        if cls.__name__ not in THEORY or not hasattr(p, "right"):
            return
        p.drawer = TheoryDrawer(self, cls.__name__, cls.title, p)
        p.drawer.closed.connect(lambda: self._theory_closed(p))
        p.split.addWidget(p.drawer)
        p.split.setStretchFactor(p.split.count() - 1, 0)
        p.drawer.hide()
        p.tabs.currentChanged.connect(lambda *_: self._theory_follows(p))
        if p.tabs.more is not None:
            p.tabs.more.currentChanged.connect(lambda *_: self._theory_follows(p))
        self._theory_follows(p)

    # ---- the actions of the bar
    def toggle_theory(self):
        p = self.current_page()
        d = getattr(p, "drawer", None)
        if d is None:
            self.bar_btn["theory"].setChecked(False)
            return
        d.asked = not d.isVisible()
        self._show_theory(p, d.asked)

    def _theory_closed(self, p):
        p.drawer.asked = False
        self.bar_btn["theory"].setChecked(False)

    def _theory_follows(self, p):
        """Another tab is in front: the panel is open if the user wants it, or if the tab is a lesson."""
        live = p.current_live()
        on = bool(live and live.lesson) if p.drawer.asked is None else p.drawer.asked
        if on != (not p.drawer.isHidden()):
            self._show_theory(p, on)
        elif on:
            p.drawer.later()

    def _show_theory(self, p, on):
        p.drawer.setVisible(on)
        if p is self.current_page():
            self.bar_btn["theory"].setChecked(on)
        if on:
            sz, w = p.split.sizes(), 500
            total = max(sum(sz), 1100)
            sz[-1] = w
            sz[0] = max(560, total - w)
            p.split.setSizes(sz)

    def toggle_inputs(self):
        p = self.current_page()
        if hasattr(p, "toggle_controls"):
            p.toggle_controls()

    def open_code(self):
        from .code_export import show_code_export_dialog
        return show_code_export_dialog(self, self.current_page())

    open_code_export_dialog = open_code

    def open_vary(self):
        from . import vary
        self._vary = vary.open_vary(self, self.current_page())
        return self._vary

    def show_checks(self):
        from .checks_info import show_checks
        return show_checks(self, type(self.current_page()).__name__)

    def current_page(self):
        idx = self.stack.currentIndex()
        if 0 <= idx < len(self._page_inst) and self._page_inst[idx] is not None:
            return self._page_inst[idx]
        return self.stack.currentWidget()

    def _nav_changed(self, row):
        it = self.nav.item(row)
        idx = None if it is None else it.data(QtCore.Qt.UserRole)
        if isinstance(idx, int):
            p = self._ensure_page(idx)
            self.stack.setCurrentIndex(idx)
            hist = self.__dict__.setdefault("_history", [])
            pos = self.__dict__.get("_hpos", -1)
            if not getattr(self, "_hmove", False) and (not hist or hist[pos] != idx):
                del hist[pos + 1:]
                hist.append(idx)
                self._hpos = len(hist) - 1
            if getattr(self, "units_dimensional", False):
                self.apply_units(p)
            self._sync_bar(p)

    def _sync_bar(self, p):
        """Title and buttons for the page in front."""
        from . import vary
        from .checks_info import CHECKS
        from .theory import THEORY
        name, home = type(p).__name__, type(p).__name__ == "WelcomePage"
        self.page_title.setText(p.title)
        self.page_hint.setText(p.hint)
        for k, b in self.bar_btn.items():
            b.setVisible(not home)
        self.bar_btn["vary"].setVisible(name in vary.SPECS)
        self.bar_btn["check"].setVisible(name in CHECKS)
        self.bar_btn["theory"].setVisible(name in THEORY)
        self.bar_btn["run"].setVisible(any(b.objectName() == "primary" for b in p.controls.findChildren(QtWidgets.QPushButton)))
        d = getattr(p, "drawer", None)
        self.bar_btn["theory"].setChecked(bool(d is not None and not d.isHidden()))

    def history_step(self, d):
        hist, pos = self.__dict__.get("_history", []), self.__dict__.get("_hpos", -1)
        k = pos + d
        if 0 <= k < len(hist):
            self._hpos, self._hmove = k, True
            try:
                self.show_page(self.pages[hist[k]])
            finally:
                self._hmove = False

    def run_primary(self):
        """⌘↩: press the first enabled Compute button of the visible tab, else of
        the page's control column."""
        page = self.current_page()
        if page is None:
            return None
        tab = page.tabs.currentWidget()
        while isinstance(tab, QtWidgets.QTabWidget):                  # grouped tabs: the visible sub-tab
            tab = tab.currentWidget()
        cands = (tab.findChildren(QtWidgets.QPushButton) if tab is not None else []) + \
            page.controls.findChildren(QtWidgets.QPushButton)
        for b in cands:
            if b.objectName() == "primary" and b.isEnabled() and b.isVisibleTo(page):
                self.log(f"⌘↩: {b.text()}")
                b.click()
                return b.text()
        self.log("⌘↩: no Compute button on this page")
        return None

    # ---- elapsed time and estimate for the running job
    def _tick_elapsed(self):
        r = self._running
        if r is None:
            return
        dt = time.monotonic() - r["t0"]
        txt = f"{r['name'].replace('_', ' ')} · {dt:,.0f} s"
        if r["frac"] and 0.02 < r["frac"] < 1.0 and dt > 2:
            txt += f" · about {dt * (1 - r['frac']) / r['frac']:,.0f} s left"
        self.elapsed.setText(txt)

    # ---- job records (Copy as Python) and kept results (sessions)
    def _record_job(self, name, kw, on_done):
        from .common import Page
        page = getattr(on_done, "__self__", None)
        if not isinstance(page, Page):
            return None
        jobs = page.__dict__.setdefault("_jobs", {})
        jobs.pop(name, None)
        self._seq += 1
        jobs[name] = dict(kw=kw, cb=on_done.__name__, key=None, seq=self._seq)
        return page

    def _store_result(self, name, kw, page, payload):
        if page is None:
            return
        rec = getattr(page, "_jobs", {}).get(name)
        if rec is None or rec["kw"] is not kw:
            return
        from . import results
        try:
            rec["key"] = results.store(name, kw, payload)
        except Exception as exc:  # noqa: BLE001
            self.log(f"result not kept for the session ({name}): {exc}")

    def replay_results(self, records):
        """Redraw kept results: records [{page, job, key, callback, kw?}] in run order."""
        from . import results
        done, missing = 0, 0
        for r in sorted(records, key=lambda r: r.get("seq", 0)):
            page = self.page.get(r.get("page"))
            cb = getattr(page, r.get("callback", ""), None) if page is not None else None
            if cb is None or not r.get("key") or not results.exists(r["key"]):
                missing += 1
                continue
            try:
                cb(results.load(r["key"]))
                jobs = page.__dict__.setdefault("_jobs", {})
                jobs[r["job"]] = dict(kw=r.get("kw", {}), cb=r["callback"], key=r["key"], seq=r.get("seq", 0))
                done += 1
            except Exception as exc:  # noqa: BLE001
                missing += 1
                self.log(f"could not redraw {r.get('job')} on {r.get('page')}: {exc}")
        self.apply_units()
        return done, missing

    # ---- units: CR3BP plots in LU/TU or km (10^3 km), days, km/s
    def set_units(self, dimensional):
        self.units_dimensional = bool(dimensional)
        if hasattr(self, "_units_actions"):
            self._units_actions[0].setChecked(not dimensional)
            self._units_actions[1].setChecked(bool(dimensional))
        self.apply_units()

    def apply_units(self, page=None):
        for p in ([page] if page is not None else self.loaded_pages()):
            if p is None:
                continue
            m = p.unit_model() if self.units_dimensional else None
            for pw in p.findChildren(pg.PlotWidget):
                pi = pw.getPlotItem()
                for name in ("bottom", "left"):
                    ax = pi.getAxis(name)
                    cur = ax.labelText or ""
                    if "[LU" in cur or "[TU]" in cur:
                        ax._unit_orig = cur                       # the page (re)drew a nondimensional label
                    orig = getattr(ax, "_unit_orig", None)
                    if orig is None:
                        continue
                    if m is None:
                        ax.setScale(1.0)
                        if cur != orig:
                            ax.setLabel(orig)
                        continue
                    if "[LU/TU]" in orig:
                        sc, lab = m.lstar / m.tstar, orig.replace("[LU/TU]", "[km/s]")
                    elif "[LU]" in orig:
                        sc, lab = m.lstar / 1e3, orig.replace("[LU]", "[10³ km]")
                    else:
                        sc, lab = m.tstar / 86400.0, orig.replace("[TU]", "[days]")
                    ax.setScale(sc)
                    ax.setLabel(lab)

    def export_notebook(self, path=None):
        from .provenance import write_notebook
        if not path:
            start = str(Path(self._session_path or (Path.home() / "session.halo.json")).with_suffix("").with_suffix(".ipynb"))
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export session as notebook", start,
                                                            "Jupyter notebook (*.ipynb)")
            if not path:
                return None
        n = write_notebook(self, path)
        self.log(f"notebook: {n} page section(s) written to {path}")
        return path

    # ---- Copy as Python, command palette
    def _show_in(self, page, method, key):
        self.show_page(self.page[page])
        getattr(self.page[page], method)(key)

    def palette_entries(self):
        out = []
        for idx, (grp, cls, _row) in enumerate(self._page_specs):
            out.append((f"Go to  {grp} › {cls.title}", lambda i=idx: self.show_page(i), PAGE_WORDS.get(cls.__name__, "")))
        from .atlas_page import ATLAS_BY_KEY
        from .missions_page import SPACECRAFT
        for key, b in ATLAS_BY_KEY.items():
            out.append((f"Body  {b.name}", lambda k=key: self._show_in("SolarSystemAtlasPage", "select_body", k)))
        for key, craft in SPACECRAFT.items():
            out.append((f"Mission  {craft[0]}", lambda k=key: self._show_in("MissionsPage", "show_mission", k)))
        ob = self.page.get("OrbitBasicsPage")
        if ob is not None:
            from .orbit_basics import PRESETS
            for name in PRESETS:
                if PRESETS[name]:
                    out.append((f"Orbit basics preset: {name}", lambda n=name: (self.show_page(ob), ob.preset.setCurrentText(n))))
        out += [(f"Open recent session  {Path(p).name}", lambda p=p: self.open_session(p))
                for p in self._recent_sessions()]
        out += self._input_entries()
        out += [("Session: save", self.save_session), ("Session: save as…", self.save_session_as),
                ("Session: open…", self.open_session), ("Session: new (reset inputs)", self.new_session),
                ("Show Python console & script editor (⌘J)", lambda: (self.console_dock.show(), self.console_dock.raise_())),
                ("Show the log", lambda: self._log_dock.show()),
                ("Code: this page in Python and MATLAB", self.open_code),
                ("Session: export as notebook…", self.export_notebook),
                ("Units: nondimensional (LU, TU)", lambda: self.set_units(False)),
                ("Units: dimensional (km, days, km/s)", lambda: self.set_units(True))]
        return out

    SHORTCUTS = [("⌘K", "Go to a page, body, mission, preset, input field or action"), ("⌘↩", "Run the page's main computation"),
                 ("⌘[ / ⌘]", "Back / forward between pages"), ("⇧⌘C", "Python and MATLAB code for what is on screen"),
                 ("F1", "Theory and how to use this page"), ("⌘S / ⇧⌘S", "Save session / save as"), ("⌘O", "Open session"),
                 ("⌘N", "New session (reset inputs)"),
                 ("Right-click a plot", "Export with provenance, or for print on white"),
                 ("Right-click a table", "Copy it or export CSV")]

    def shortcuts_help(self):
        rows = "".join(f"<tr><td><b>{html.escape(k)}</b></td><td>{html.escape(v)}</td></tr>" for k, v in self.SHORTCUTS)
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Keyboard shortcuts")
        box.setTextFormat(QtCore.Qt.RichText)
        box.setText(f"<table cellpadding=4>{rows}</table>")
        box.exec()

    def page_help(self):
        self.toggle_theory()

    def _input_entries(self):
        """'Field  Page › Label' entries: jump to an input and focus it."""
        out = []
        for p in self.pages:
            for form in p.controls.findChildren(QtWidgets.QFormLayout):
                for r in range(form.rowCount()):
                    lab = form.itemAt(r, QtWidgets.QFormLayout.LabelRole)
                    fld = form.itemAt(r, QtWidgets.QFormLayout.FieldRole)
                    if lab is None or fld is None or fld.widget() is None:
                        continue
                    lw = lab.widget()
                    text = lw.text() if isinstance(lw, QtWidgets.QLabel) else (
                        lw.currentText() if isinstance(lw, QtWidgets.QComboBox) else "")
                    text = text.strip()
                    if not text:
                        continue
                    box = form.parentWidget()
                    grp = box.title() if isinstance(box, QtWidgets.QGroupBox) else ""
                    out.append((f"Field  {p.title} › {grp + ' › ' if grp else ''}{text}",
                                lambda p=p, w_=fld.widget(): self.focus_input(p, w_)))
        return out

    def focus_input(self, page, widget):
        self.show_page(page)
        sc = page.controls.parentWidget()
        while sc is not None and not isinstance(sc, QtWidgets.QScrollArea):
            sc = sc.parentWidget()
        if sc is not None:
            sc.ensureWidgetVisible(widget)
        widget.setFocus(QtCore.Qt.ShortcutFocusReason)

    def open_palette(self):
        from .palette import CommandPalette
        dlg = CommandPalette(self, self.palette_entries())
        dlg.move(self.geometry().center() - dlg.rect().center())
        dlg.exec()

    def show_about(self):
        """Version, licence and the credits the bundled data require."""
        from .. import __version__
        QtWidgets.QMessageBox.about(
            self, "About Halo",
            f"<h3>Halo {__version__}</h3>"
            "<p>Trajectory design and dynamical systems theory. BSD 3-Clause licence, © 2026 Gianluca Molinari.</p>"
            "<p><b>Planet textures</b> (Earth, Mars, Sun, Mercury, Venus, Jupiter, Saturn and its rings, Uranus, "
            "Neptune, Ceres, Milky Way): Solar System Scope, CC BY 4.0, from NASA mission data.<br>"
            "<b>Moon</b>: NASA SVS CGI Moon Kit (LRO). <b>Other moons, Pluto, Charon</b>: NASA/JPL-Caltech, USGS "
            "Astrogeology, Space Science Institute, JHUAPL/SwRI.<br>"
            "<b>Small-body shapes</b>: published spacecraft and radar shape models; sources in "
            "<code>data/shapes/ATTRIBUTION.md</code>.<br>"
            "<b>Spacecraft models</b>: NASA 3D Resources and NASA/JPL-Caltech; list in "
            "<code>data/models/ATTRIBUTION.md</code>.<br>"
            "<b>Ephemerides</b>: JPL DE440 and NAIF SPICE kernels; small-body data from JPL Horizons and SBDB.</p>"
            "<p>Full list: <code>data/textures/ATTRIBUTION.md</code> in the installation.</p>")

    def _build_menu2(self):
        bar = self.menuBar()
        em = bar.addMenu("&Edit")
        a_undo = em.addAction("Undo")
        a_undo.setShortcut(QtGui.QKeySequence.Undo)
        a_undo.triggered.connect(lambda: getattr(self.current_page(), "_undo", None) and self.current_page()._undo.undo())
        a_redo = em.addAction("Redo")
        a_redo.setShortcut(QtGui.QKeySequence.Redo)
        a_redo.triggered.connect(lambda: getattr(self.current_page(), "_undo", None) and self.current_page()._undo.redo())
        em.addSeparator()
        a = em.addAction("Code for this page (Python, MATLAB)…")
        a.setShortcut(QtGui.QKeySequence("Ctrl+Shift+C"))
        a.triggered.connect(self.open_code)
        vm = bar.addMenu("&View")
        a = vm.addAction("Go to… (command palette)")
        a.setShortcut(QtGui.QKeySequence("Ctrl+K"))
        a.triggered.connect(self.open_palette)
        a_insp = vm.addAction("Toggle inspector pane")
        a_insp.setShortcut(QtGui.QKeySequence("Ctrl+B"))
        a_insp.triggered.connect(lambda: hasattr(self.current_page(), "toggle_controls") and self.current_page().toggle_controls())
        if hasattr(self, "console_dock"):
            a_con = self.console_dock.toggleViewAction()
            a_con.setShortcut(QtGui.QKeySequence("Ctrl+J"))
            vm.addAction(a_con)
        vm.addAction(self._log_dock.toggleViewAction())
        tm = vm.addMenu("Theme")
        tgrp = QtGui.QActionGroup(self)
        self._theme_actions = {}
        for tkey, tmeta in THEMES.items():
            ta = tm.addAction(tmeta["name"])
            ta.setCheckable(True)
            tgrp.addAction(ta)
            ta.triggered.connect(lambda _=False, tk=tkey: self.set_theme(tk))
            self._theme_actions[tkey] = ta
        self._theme_actions["dark"].setChecked(True)
        um = vm.addMenu("Units (CR3BP plots)")
        grp = QtGui.QActionGroup(self)
        a1 = um.addAction("Nondimensional (LU, TU)")
        a2 = um.addAction("Dimensional (10³ km, days, km/s)")
        for a, v in ((a1, False), (a2, True)):
            a.setCheckable(True)
            grp.addAction(a)
            a.triggered.connect(lambda _=False, v=v: self.set_units(v))
        a1.setChecked(True)
        self._units_actions = (a1, a2)
        vm.addSeparator()
        a = vm.addAction("Back")
        a.setShortcut(QtGui.QKeySequence("Ctrl+["))
        a.triggered.connect(lambda: self.history_step(-1))
        a = vm.addAction("Forward")
        a.setShortcut(QtGui.QKeySequence("Ctrl+]"))
        a.triggered.connect(lambda: self.history_step(+1))
        a = em.addAction("Run this page's main computation")
        a.setShortcut(QtGui.QKeySequence("Ctrl+Return"))
        a.triggered.connect(self.run_primary)
        hm = bar.addMenu("&Help")
        hm.addAction("About Halo and data credits", self.show_about)
        hm.addAction("Copy diagnostics (for a bug report)", self.copy_diagnostics)
        a = hm.addAction("Toggle page guide")
        a.setShortcut(QtGui.QKeySequence("F1"))
        a.triggered.connect(self.page_help)
        a = hm.addAction("Keyboard shortcuts")
        a.triggered.connect(self.shortcuts_help)
        a = hm.addAction("Validation record")
        a.triggered.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(
            str(Path(__file__).resolve().parents[3] / "docs" / "validation.md"))))

        from .checks_info import show_checks
        hm.addAction("Compare with published numbers…", lambda: show_checks(self))

    def copy_diagnostics(self) -> str:
        """Copy redacted system & backend diagnostics to clipboard for bug reports (B7)."""
        import platform
        import PySide6
        from .. import __version__
        home = str(Path.home())
        backends = []
        for mod in ("spiceypy", "scipy", "contourpy", "matplotlib"):
            try:
                __import__(mod)
                backends.append(mod)
            except Exception:
                pass
        last_err = next((m for lvl, m in reversed(getattr(self, "_log_lines", [])) if lvl == "error"), "none")
        last_err = str(last_err).replace(home, "~")
        txt = (
            f"Halo Diagnostics (redacted)\n"
            f"  Halo version:   {__version__}\n"
            f"  OS / Platform:  {platform.system()} {platform.release()} ({platform.machine()})\n"
            f"  Python:         {platform.python_version()}\n"
            f"  PySide6 / Qt:   {PySide6.__version__} / {QtCore.qVersion()}\n"
            f"  Libraries:      {', '.join(backends) or 'none'}\n"
            f"  Active page:    {type(self.current_page()).__name__}\n"
            f"  Last error:     {last_err}\n"
        )
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setText(txt)
        self.log("Diagnostics copied to clipboard (paths redacted)")
        return txt

    @staticmethod
    def _log_level(msg):
        m = msg.lower()
        if m.startswith(("error", "display error")) or "traceback" in m or " failed" in m:
            return "error"
        if m.startswith(("cancelled", "could not", "unknown")) or "discarded" in m or "not converged" in m \
                or "not kept" in m or "not found" in m:
            return "warn"
        return "info"

    def _append_log(self, level, msg):
        colour = {"error": "#ff8a70", "warn": "#ffcf8a"}.get(level)
        stamp = time.strftime("%H:%M:%S")
        body = html.escape(msg).replace("\n", "<br>")
        self.logw.appendHtml(f"<span style='color:#6b7384'>{stamp}</span> "
                             + (f"<span style='color:{colour}'>{body}</span>" if colour else body))

    def log(self, msg):
        if not hasattr(self, "_log_lines"):              # before the log dock exists (page construction)
            print(msg)
            return
        level = self._log_level(msg)
        self._log_lines.append((level, msg))
        del self._log_lines[:-4000]
        if not self.log_errors_only.isChecked() or level != "info":
            self._append_log(level, msg)
        self.status.setText(msg.splitlines()[0][:160])

    def _refill_log(self, *_):
        self.logw.clear()
        for level, msg in self._log_lines:
            if not self.log_errors_only.isChecked() or level != "info":
                self._append_log(level, msg)

    def _clear_log(self):
        self._log_lines.clear()
        self.logw.clear()

    def run(self, name, on_done, guard=None, **kw):
        """guard() -> key of the inputs; a result whose inputs changed while it
        ran (or waited in the queue) is discarded instead of drawn over the
        current selection. A job submitted while another runs is queued."""
        if self.jobs.busy:
            q = self.__dict__.setdefault("_queue", [])
            q.append((name, on_done, guard, kw, guard() if guard is not None else None))
            self.log(f"queued: {name.replace('_', ' ')} ({len(q)} waiting; it starts when the running job ends)")
            return
        self._start_job(name, on_done, guard, kw)

    def _start_job(self, name, on_done, guard, kw, key=None):
        jid = self.jobs.submit(name, **kw)
        page = self._record_job(name, kw, on_done)
        self._meta[jid] = (name, kw, page, time.monotonic())
        self._running = dict(name=name, t0=time.monotonic(), frac=None)
        if guard is not None:
            key = guard() if key is None else key

            def checked(payload, key=key, cb=on_done):
                if guard() != key:
                    self.log(f"{name.replace('_', ' ')}: result discarded (its inputs changed while it ran)")
                    return
                cb(payload)
            on_done = checked
        self._cb[jid] = on_done
        self.bar.show()
        self.cancel_btn.show()
        self.log(f"started: {name.replace('_', ' ')}")

    def _start_queued(self):
        q = self.__dict__.get("_queue", [])
        if q and not self.jobs.busy:
            name, on_done, guard, kw, key = q.pop(0)
            self._start_job(name, on_done, guard, kw, key)
        elif not self.jobs.busy:
            after, self._after = self.__dict__.get("_after", []), []
            for fn in after:
                fn()

    def when_idle(self, fn):
        """Call fn once the running job and those waiting have ended; at once if there are none."""
        if self.jobs.busy:
            self.__dict__.setdefault("_after", []).append(fn)
        else:
            fn()

    def poll(self):
        self._tick_elapsed()
        for kind, jid, payload in self.jobs.poll():
            if kind == "progress":
                self.log(payload)
                m = re.search(r"(\d+)\s*/\s*(\d+)", payload)
                if m and self._running is not None and int(m.group(2)) > 0:
                    self._running["frac"] = min(int(m.group(1)) / int(m.group(2)), 1.0)
                continue
            meta = self._meta.pop(jid, None)
            if not self.jobs.busy:
                self._running = None
                self.elapsed.setText("")
            if kind == "done" and meta is not None:
                self._store_result(meta[0], meta[1], meta[2], payload)
            cb = self._cb.pop(jid, None)
            if not self.jobs.busy:
                self.bar.hide()
                self.cancel_btn.hide()
            if kind == "error":
                if self.current_page() is not None and meta is not None:           # a failed job is not part of the page's script
                    for p in self.pages:
                        if getattr(p, "_tab_jobs", {}).get(meta[0], {}).get("kw") is not None and all(
                                v is meta[1].get(k) for k, v in p._tab_jobs[meta[0]]["kw"].items()):
                            p._tab_jobs.pop(meta[0])
                self.log("cancelled" if payload == "cancelled" else "error:\n" + payload)
                if payload != "cancelled":
                    self.status.setText("error: " + payload.strip().splitlines()[-1][:150])
            elif cb is not None:
                try:
                    cb(payload)
                    self.status.setText("done")
                    self.apply_units(self.current_page())
                except Exception:  # noqa: BLE001
                    import traceback
                    self.log("display error:\n" + traceback.format_exc())
        self._start_queued()

    def cancel(self):
        n = len(self.__dict__.get("_queue", []))
        self.__dict__["_queue"] = []
        self.__dict__["_after"] = []
        if n:
            self.log(f"cancelled {n} queued job(s)")
        self._running = None
        self.elapsed.setText("")
        jid = self.jobs.cancel()
        self._cb.pop(jid, None)
        self.bar.hide()
        self.cancel_btn.hide()
        self.log("cancelled")

    def set_theme(self, name: str):
        app = QtWidgets.QApplication.instance()
        if app is not None:
            apply_theme(app, name)
        t = THEMES.get(name, THEMES["dark"])
        for p in self.loaded_pages():
            for pw in p.findChildren(pg.PlotWidget):
                pw.setBackground(t["pg_bg"])
                if hasattr(pw, "theme_changed"):
                    pw.theme_changed()
            for v in p.findChildren(MathView):
                v.set_math(v.source())                     # the formulas are pictures in the colour of the text
            p.theme_changed()
        if name in getattr(self, "_theme_actions", {}):
            self._theme_actions[name].setChecked(True)
        if not os.environ.get("HALO_NO_WINDOW_STATE"):
            self._session_settings().setValue("window/theme", name)

    # ---- drag and drop: a session (.json) or a trajectory
    def dragEnterEvent(self, e):
        exts = (".json", *self.TRAJECTORIES)
        if e.mimeData().hasUrls() and any(u.toLocalFile().lower().endswith(exts) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            self.open_file(u.toLocalFile())

    TRAJECTORIES = (".oem", ".csv", ".txt")

    def open_file(self, path):
        """Open a session, or a trajectory on its page."""
        if path.lower().endswith(".json"):
            self.open_session(path)
        elif path.lower().endswith(self.TRAJECTORIES):
            p = self.page["OwnTrajectoryPage"]
            p.path = Path(path)                                        # not the example
            self.show_page(p)
            p.open(path)
        else:
            self.log(f"cannot open {path}: not a Halo session and not a trajectory (.oem, .csv, .txt)")

    # ---- window geometry, dock layout and last page across launches
    def restore_window_state(self):
        st = self._session_settings()
        if os.environ.get("HALO_NO_WINDOW_STATE") or os.environ.get("MDAPP_NO_WINDOW_STATE"):
            return
        g, d = st.value("window/geometry"), st.value("window/state")
        if g is not None:
            self.restoreGeometry(g)
        if d is not None:
            self.restoreState(d)
        name = st.value("window/page")
        if name in self.page:
            self.show_page(self.page[name])
        self.set_units(st.value("window/dimensional", "false") in (True, "true"))
        th = st.value("window/theme")
        if th in THEMES:
            self.set_theme(th)

    def save_window_state(self):
        if os.environ.get("HALO_NO_WINDOW_STATE") or os.environ.get("MDAPP_NO_WINDOW_STATE"):
            return
        st = self._session_settings()
        st.setValue("window/geometry", self.saveGeometry())
        st.setValue("window/state", self.saveState())
        st.setValue("window/page", type(self.current_page()).__name__)
        st.setValue("window/dimensional", bool(self.units_dimensional))

    def closeEvent(self, e):
        from . import session as _ses
        _ses.autosave(self)
        self.save_window_state()
        self.timer.stop()
        if hasattr(self, "_clock_timer"):
            self._clock_timer.stop()
        self.jobs.close()
        super().closeEvent(e)

    # ---- session: save/restore every page's form state
    def open_trajectory(self):
        p = self.page["OwnTrajectoryPage"]
        self.show_page(p)
        p.open()

    def _build_menu(self):
        bar = self.menuBar()
        bar.setNativeMenuBar(True)
        m = bar.addMenu("&File")
        act_new = m.addAction("New Session")
        act_new.setShortcut(QtGui.QKeySequence.New)
        act_new.triggered.connect(self.new_session)
        act_open = m.addAction("Open Session…")
        act_open.setShortcut(QtGui.QKeySequence.Open)
        act_open.triggered.connect(self.open_session)
        act_traj = m.addAction("Open Trajectory…")
        act_traj.triggered.connect(self.open_trajectory)
        act_save = m.addAction("Save Session")
        act_save.setShortcut(QtGui.QKeySequence.Save)
        act_save.triggered.connect(self.save_session)
        act_save_as = m.addAction("Save Session As…")
        act_save_as.setShortcut(QtGui.QKeySequence.SaveAs)
        act_save_as.triggered.connect(self.save_session_as)
        act_nb = m.addAction("Export Session as Notebook…")
        act_nb.triggered.connect(self.export_notebook)
        m.addSeparator()
        self._recent_menu = m.addMenu("Recent Sessions")
        self._refresh_recent_menu()
        m.addSeparator()
        quit_act = m.addAction("Quit")
        quit_act.setShortcut(QtGui.QKeySequence.Quit)
        quit_act.triggered.connect(self.close)

    def _session_settings(self):
        return QtCore.QSettings("halo", os.environ.get("HALO_SETTINGS_PROFILE","halo"))

    def _recent_sessions(self):
        s = self._session_settings()
        return [p for p in (s.value("recent_sessions") or []) if Path(p).is_file()][:8]

    def _push_recent(self, path):
        s = self._session_settings()
        path = str(Path(path).resolve())
        items = [p for p in self._recent_sessions() if p != path]
        items.insert(0, path)
        s.setValue("recent_sessions", items[:8])
        self._refresh_recent_menu()

    def _refresh_recent_menu(self):
        if not hasattr(self, "_recent_menu"):
            return
        self._recent_menu.clear()
        items = self._recent_sessions()
        if not items:
            a = self._recent_menu.addAction("(none)")
            a.setEnabled(False)
            return
        for p in items:
            a = self._recent_menu.addAction(p)
            a.triggered.connect(lambda _=False, pp=p: self.open_session(pp))

    def new_session(self):
        from . import session
        fresh = getattr(self, "_fresh_state", None)
        if fresh is not None:
            session.apply(self, fresh)
            self.log("new session (inputs reset to startup defaults)")
        else:
            self.log("new session: no startup snapshot available; inputs unchanged")
        self._session_path = None
        self.setWindowTitle("Halo")

    def open_session(self, path=None):
        from . import session
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open session", str(Path.home()), "Halo session (*.halo.json *.json)")
            if not path:
                return
        if not Path(path).is_file():
            self.log(f"session file not found: {path}")
            return
        try:
            info = session.load(self, path)
        except Exception as exc:                                  # noqa: BLE001
            self.log(f"open session failed: {exc}")
            return
        self._session_path = str(Path(path).resolve())
        self._push_recent(self._session_path)
        self.setWindowTitle(f"Halo — {Path(path).name}")
        extras = ""
        if info["warnings"]:
            extras += " (" + "; ".join(info["warnings"]) + ")"
        if info["missing"]:
            extras += f" [{len(info['missing'])} key(s) skipped: different app build?]"
        self.log(f"opened session: {path}{extras}")

    def save_session(self):
        if self._session_path is None:
            return self.save_session_as()
        return self._save_session_to(self._session_path)

    def save_session_as(self):
        suggested = str(Path.home() / "session.halo.json")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save session", suggested, "Halo session (*.halo.json *.json)")
        if not path:
            return None
        return self._save_session_to(path)

    def _save_session_to(self, path):
        from . import session
        try:
            out = session.save(self, path)
        except Exception as exc:                                  # noqa: BLE001
            self.log(f"save session failed: {exc}")
            return None
        self._session_path = str(out.resolve())
        self._push_recent(self._session_path)
        self.setWindowTitle(f"Halo — {out.name}")
        self.log(f"saved session: {out}")
        return str(out)


def dark_palette(app):
    apply_theme(app, "dark")


def _macos_app_name(name):
    """Menu-bar name on macOS when started from a plain Python executable
    (sets CFBundleName of the main bundle through the Objective-C runtime)."""
    if sys.platform != "darwin":
        return
    try:
        import ctypes
        import ctypes.util
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
        objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
        msg = objc.objc_msgSend
        msg.restype = ctypes.c_void_p
        msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cls, sel = objc.objc_getClass, objc.sel_registerName
        bundle = msg(cls(b"NSBundle"), sel(b"mainBundle"))
        info = msg(bundle, sel(b"localizedInfoDictionary")) or msg(bundle, sel(b"infoDictionary"))
        if not info:
            return
        msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
        val = msg(cls(b"NSString"), sel(b"stringWithUTF8String:"), name.encode())
        key = msg(cls(b"NSString"), sel(b"stringWithUTF8String:"), b"CFBundleName")
        msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        msg(info, sel(b"setObject:forKey:"), val, key)
    except Exception:  # noqa: BLE001  (cosmetic only)
        pass


def _check_library(say):
    """One small computation with each part that a package could lack: ephemeris, sparse solver, tori, Lambert arcs."""
    import numpy as np

    from .. import _kernels as K
    from .. import constants as C
    from .. import tori
    from .. import workflows as S
    quiet = lambda *_: None  # noqa: E731
    h = S.ross_benchmarks_job(classes=[(2, 1)], progress=quiet)["hits"][0]
    eph = S.cycler_ephemeris_job(h.model, h.state, h.period, "earth-moon", revs=1, dates=1, progress=quiet)["ok"]
    say(f"cycler in the ephemeris model: {'found' if eph else 'NOT FOUND'}")
    po = S.family("earth-moon", "L2", "halo-S", 30)[20]
    torus = tori.surface_about(po, 1000.0 / po.model.lstar)[0].residual < 1e-9
    say(f"torus about a halo orbit: {'found' if torus else 'NOT FOUND'}")
    r1, r2 = np.array([[C.AU], [0.0], [0.0]], order="F"), np.array([[0.0], [0.75 * C.AU], [0.01 * C.AU]], order="F")
    arcs = int(K.md_lambert_all(5, r1, r2, np.array([800 * C.DAY]), C.GM["SUN"], 2)[2][0])
    say(f"Lambert arcs: {arcs}")
    return bool(eph and torus and arcs >= 3)


def self_check(seconds=240):
    """Open every page, compute one connection in the worker process and one case of each solver; used after packaging. Returns the exit code."""
    import faulthandler
    import multiprocessing as mp
    import traceback
    mp.freeze_support()
    path = os.environ.get("HALO_CHECK_LOG")
    out = open(path, "w", encoding="utf-8") if path else sys.stdout
    if out is not None:         # None: a packaged Windows application has no console
        if hasattr(out, "reconfigure"):
            out.reconfigure(errors="replace")
        faulthandler.enable(out)

    def say(text):              # at once, so that the report shows how far a crash got
        if out is not None:
            print(text, file=out, flush=True)

    code = 1
    try:
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["halo"])
        w = MainWindow()
        for i, (_group, cls, _row) in enumerate(w._page_specs):
            w._ensure_page(i)
            say(f"{cls.title}: opened")
        page = w.page["ConnectionsPage"]
        w.show_page(page)
        w.run_primary()
        end, idle = time.monotonic() + seconds, []
        w.when_idle(lambda: idle.append(True))
        while not idle and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)
        found = page.table.rowCount()
        say(f"connections found: {found}")
        ok = _check_library(say)
        code = 0 if idle and found and ok else 1
        say("all right" if code == 0 else "failed")
        w.close()
    except Exception:  # noqa: BLE001
        say(traceback.format_exc())
    if path:
        faulthandler.disable()
        out.close()
    return code


def main(argv=None):
    import multiprocessing as mp
    mp.freeze_support()
    app_name = os.environ.get("HALO_APP_NAME", "Halo")
    app = QtWidgets.QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(app_name)
    app.setApplicationDisplayName(app_name)
    _macos_app_name(app_name)
    icon = Path(os.environ.get("HALO_ICON") or os.environ.get("MDAPP_ICON") or Path(__file__).with_name("icon.png"))
    if icon.exists():
        app.setWindowIcon(QtGui.QIcon(str(icon)))
    dark_palette(app)
    w = MainWindow()
    w.setWindowTitle(app_name)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
