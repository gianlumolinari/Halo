"""The main window without its worker process: jobs run at once, in the test."""
import pytest


@pytest.fixture
def window(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("HALO_NO_WINDOW_STATE", "1")              # tests leave the user's window layout alone
    from PySide6 import QtWidgets
    from halo.gui import app as A
    from halo import workflows as S
    from halo.gui import results as R
    monkeypatch.setattr(R, "ROOT", tmp_path / "results-gui")          # kept results go to a scratch folder
    from halo.gui import session as _ses
    monkeypatch.setattr(_ses, "AUTOSAVE", tmp_path / "autosave.halo.json")
    qa = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = A.MainWindow()
    w.jobs.close()
    from PySide6 import QtCore
    ini = str(tmp_path / "settings.ini")                       # recent sessions etc. stay out of the user's settings
    w._session_settings = lambda: QtCore.QSettings(ini, QtCore.QSettings.IniFormat)
    w._defer, w._pending, w._log = False, [], []

    def run(name, on_done, guard=None, **kw):                 # synchronous: the service, then the view
        key = guard() if guard else None

        page = w._record_job(name, kw, on_done)               # as MainWindow.run

        def go():
            out = getattr(S, name)(**kw, progress=lambda *_: None)
            w._store_result(name, kw, page, out)
            if guard is not None and guard() != key:          # same rule as MainWindow.run
                w._log.append(f"{name}: result discarded")
                return
            on_done(out)
        if w._defer:
            w._pending.append(go)
        else:
            go()
    w.run = run

    def flush():
        while w._pending:
            w._pending.pop(0)()
    w.flush = flush
    yield w
    w.close()
    del qa
