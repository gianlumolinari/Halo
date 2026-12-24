"""A busy JPL service, and the pace of the animation on unevenly spaced points."""
import types

import numpy as np
import pytest

from halo import jpl


def _service(monkeypatch, codes):
    pauses, asked = [], []

    def get(url, **_kw):
        asked.append(url)
        code = codes[min(len(asked), len(codes)) - 1]
        return types.SimpleNamespace(status_code=code, from_cache=True, text="busy", headers={}, json=lambda: {"signature": {}, "data": [1]})
    monkeypatch.setattr(jpl, "_session", lambda: types.SimpleNamespace(get=get))
    monkeypatch.setattr(jpl.time, "sleep", pauses.append)
    return asked, pauses


def test_a_busy_service_is_asked_again_after_a_pause(monkeypatch):
    asked, pauses = _service(monkeypatch, [503, 503, 200])
    assert jpl.get("sbdb", {"sstr": "x"})
    assert len(asked) == 3 and pauses == [2.0, 5.0]


def test_a_service_that_stays_busy_gives_an_error(monkeypatch):
    asked, _ = _service(monkeypatch, [503])
    with pytest.raises(jpl.JPLError, match="503"):
        jpl.get("sbdb", {"sstr": "x"})
    assert len(asked) == 4


def test_animation_runs_at_an_even_pace():
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from halo.gui.views import Animation
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    a = Animation()
    t = np.r_[np.linspace(0, 1, 900), np.linspace(1, 10, 101)[1:]]         # dense at the start, as at a flyby
    a.load(t, np.c_[t, t, 0 * t], [], speeds=(("normal", 5.0),), grid=False)
    shown = [0.0]
    while shown[-1] < 9.5:
        a._tick()
        shown.append(float(a.t[a.slider.value()]))
    step = 5.0 * a.timer.interval() / 1000.0
    assert np.abs(np.array(shown) - step * np.arange(len(shown))).max() < 0.1
