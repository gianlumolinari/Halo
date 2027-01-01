"""A small Python editor inside the window: run, change and save the code a page gives."""
from __future__ import annotations

import contextlib
import io
import re
import traceback
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .theme import current_theme

START = """# Press Code on any page and "Open in the Python console", or write your own.
import numpy as np
from halo import cr3bp
from halo.models import CR3BP

m = CR3BP.system("earth-moon")
family = cr3bp.lyapunov_family(m, "L1", n=30)
orbit = family[10]
print("C =", orbit.jacobi, " period =", orbit.period * m.tstar / 86400, "days")
"""


class Highlighter(QtGui.QSyntaxHighlighter):
    """Colours for Python (comment "#") or MATLAB and GMAT (comment "%"), readable on the background of the theme."""

    def __init__(self, doc, comment="#"):
        super().__init__(doc)
        self._rules = []
        word, string, number, remark = (("#0b62a8", "#17713b", "#9a4b00", "#5d6980") if current_theme() == "light" else
                                        ("#7dd3fc", "#86efac", "#fcd34d", "#94a3b8"))
        kw_fmt = QtGui.QTextCharFormat()
        kw_fmt.setForeground(QtGui.QColor(word))
        kw_fmt.setFontWeight(QtGui.QFont.Weight.Bold)
        kws = (
            "and|as|assert|break|class|continue|def|elif|else|except|False|finally|for|from|"
            "if|import|in|is|lambda|None|not|or|pass|raise|return|True|try|while|with|yield"
            + ("|end|function|elseif|true|false" if comment == "%" else "")
        )
        self._rules.append((re.compile(rf"\b(?:{kws})\b"), kw_fmt))
        str_fmt = QtGui.QTextCharFormat()
        str_fmt.setForeground(QtGui.QColor(string))
        self._rules.append((re.compile(r'"[^"\n]*"|\'[^\'\n]*\''), str_fmt))
        num_fmt = QtGui.QTextCharFormat()
        num_fmt.setForeground(QtGui.QColor(number))
        self._rules.append((re.compile(r"\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b"), num_fmt))
        com_fmt = QtGui.QTextCharFormat()
        com_fmt.setForeground(QtGui.QColor(remark))
        self._rules.append((re.compile(rf"{comment}[^\n]*"), com_fmt))

    def highlightBlock(self, text: str):
        for rx, fmt in self._rules:
            for m in rx.finditer(text):
                self.setFormat(m.start(), m.end() - m.start(), fmt)


class PythonConsoleDock(QtWidgets.QDockWidget):
    def __init__(self, win, parent=None):
        super().__init__("Python console", parent or win)
        self.setObjectName("PythonConsoleDock")
        self.win = win
        self._ns: dict = {}
        self._reset_namespace()

        body = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(body)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(4)

        bar = QtWidgets.QHBoxLayout()
        b_run = QtWidgets.QPushButton("Run (⌘↩)")
        b_run.setProperty("role", "primary")
        b_run.clicked.connect(lambda: self.run_script())
        b_open = QtWidgets.QPushButton("Open .py")
        b_open.clicked.connect(self._open_file)
        b_save = QtWidgets.QPushButton("Save .py")
        b_save.clicked.connect(self._save_file)
        b_clr = QtWidgets.QPushButton("Clear")
        b_clr.clicked.connect(lambda: self.output.clear())
        for w in (b_run, b_open, b_save, b_clr):
            bar.addWidget(w)
        bar.addStretch(1)
        v.addLayout(bar)

        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.editor = QtWidgets.QPlainTextEdit()
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        font.setPointSize(11)
        self.editor.setFont(font)
        self.editor.setPlainText(START)
        Highlighter(self.editor.document())

        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(font)
        self.output.setPlaceholderText("Script output appears here. Names ready to use: halo, np, win, page")

        split.addWidget(self.editor)
        split.addWidget(self.output)
        split.setSizes([220, 140])
        v.addWidget(split, 1)

        sc = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Return"), self.editor)
        sc.activated.connect(self.run_script)
        self.setWidget(body)

    def _reset_namespace(self):
        import numpy as np
        import halo
        self._ns = {
            "halo": halo,
            "np": np,
            "win": self.win,
        }

    def _open_file(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a script", "", "Python scripts (*.py)")
        if p:
            self.editor.setPlainText(Path(p).read_text(encoding="utf-8"))

    def _save_file(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the script", "script.py", "Python scripts (*.py)")
        if p:
            Path(p).write_text(self.editor.toPlainText(), encoding="utf-8")
            self.output.appendPlainText(f"Saved script to {p}")

    def run_script(self, code: str | None = None) -> tuple[bool, str]:
        src = self.editor.toPlainText() if code is None else code
        self._ns["page"] = self.win.current_page() if hasattr(self.win, "current_page") else None
        buf = io.StringIO()
        ok = True
        try:
            import matplotlib.pyplot as plt
            plt.ion()                           # plots open beside the window and do not block it
        except ImportError:
            pass
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                exec(compile(src, "<halo-console>", "exec"), self._ns, self._ns)
            except Exception:  # noqa: BLE001
                ok = False
                traceback.print_exc()
        out = buf.getvalue().rstrip()
        if out:
            self.output.appendPlainText(out)
        else:
            self.output.appendPlainText("[ok]" if ok else "[error]")
        return ok, out
