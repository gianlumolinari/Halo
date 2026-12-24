"""Save and restore a GUI session (every page's form state and the nav row).

A session file is a small JSON bundle with the current value of every input
widget on each page's control column (QSpinBox, QDoubleSpinBox, QDateEdit,
QComboBox, QCheckBox, QLineEdit), and a reference to the stored
result of each page's worker jobs (kept in the result cache, see
``gui/results.py``); a result missing from the cache is recomputed from the
inputs. The Mission Summary save (``.h5``) remains the way to persist a
selected mission candidate.

Widgets are identified by ``(widget_type, index_within_type)`` within the
page's control pane. The index comes from ``QWidget.findChildren`` which
returns widgets in construction order, so round-trips survive as long as the
app build is the same. The session file is stamped with the app version and
a schema version; a load from a mismatched build is warned about but applied
leniently (unknown keys are ignored, missing keys keep their defaults).
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from PySide6 import QtWidgets


SCHEMA = "halo-session/v2"

# Order matters: findChildren returns in construction order within each
# requested type, so the iteration below is stable across runs of the same
# build.
_TYPES = (
    QtWidgets.QDoubleSpinBox,
    QtWidgets.QSpinBox,
    QtWidgets.QDateEdit,
    QtWidgets.QComboBox,
    QtWidgets.QCheckBox,
    QtWidgets.QLineEdit,
)


def _tname(w):
    for T in _TYPES:
        if isinstance(w, T):
            return T.__name__
    return None


def _get(w):
    if isinstance(w, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox)):
        return w.value()
    if isinstance(w, QtWidgets.QDateEdit):
        return w.date().toString("yyyy-MM-dd")
    if isinstance(w, QtWidgets.QComboBox):
        return {"index": w.currentIndex(), "text": w.currentText()}
    if isinstance(w, QtWidgets.QCheckBox):
        return w.isChecked()
    if isinstance(w, QtWidgets.QLineEdit):
        return w.text()
    return None


def _set(w, v):
    from PySide6 import QtCore
    if v is None:
        return
    try:
        if isinstance(w, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox)):
            w.setValue(type(w.value())(v))
            return
        if isinstance(w, QtWidgets.QDateEdit):
            d = QtCore.QDate.fromString(str(v), "yyyy-MM-dd")
            if d.isValid():
                w.setDate(d)
            return
        if isinstance(w, QtWidgets.QComboBox):
            text = v.get("text") if isinstance(v, dict) else None
            idx = v.get("index") if isinstance(v, dict) else None
            if text is not None:
                i = w.findText(text)
                if i >= 0:
                    w.setCurrentIndex(i)
                    return
            if isinstance(idx, int) and 0 <= idx < w.count():
                w.setCurrentIndex(idx)
            return
        if isinstance(w, QtWidgets.QCheckBox):
            w.setChecked(bool(v))
            return
        if isinstance(w, QtWidgets.QLineEdit):
            w.setText(str(v))
    except Exception:                    # pragma: no cover (defensive: skip malformed values)
        return


def _ensure_semantic_names(page):
    """Assign stable objectName keys from page attribute names when unset."""
    ctrl = getattr(page, "controls", None)
    if ctrl is None:
        return
    used = {w.objectName() for T in _TYPES for w in ctrl.findChildren(T) if w.objectName()}
    for attr, obj in vars(page).items():
        if attr.startswith("_") or not isinstance(obj, _TYPES):
            continue
        if not obj.objectName() and attr not in used:
            obj.setObjectName(attr)
            used.add(attr)


def _iter_widgets(page):
    """Input widgets keyed by semantic ``TypeName:objectName`` (when named) or
    legacy positional ``TypeName_i`` fallback."""
    ctrl = getattr(page, "controls", None)
    if ctrl is None:
        return
    _ensure_semantic_names(page)
    for T in _TYPES:
        for i, w in enumerate(ctrl.findChildren(T)):
            name = w.objectName()
            key = f"{T.__name__}:{name}" if name else f"{T.__name__}_{i}"
            yield key, f"{T.__name__}_{i}", w


def collect_page_state(page):
    return {k: _get(w) for k, _leg, w in _iter_widgets(page)}


RETIRED = {"QSpinBox:gens", "QSpinBox:restarts"}         # inputs of earlier versions that nothing replaces one to one


def apply_page_state(page, state, missing=None):
    """Restore widget values in two passes so dependent updates do not
    overwrite saved spin/date values.

    Pass 1 sets combo boxes and checkboxes: these often trigger handlers
    that recompute ranges and reset downstream spin values to defaults
    (e.g. HeteroclinicPage switches the Jacobi range when `kind` or
    `system` changes). Pass 2 sets numeric and text values, overriding
    any defaults written by those handlers."""
    found = {}
    legacy = {}
    for k, leg, w in _iter_widgets(page):
        found[k] = w
        legacy[leg] = w

    def _resolve(k):
        w = found.get(k)
        if w is not None:
            return w
        return legacy.get(k)

    def _expected_type(k):
        if ":" in k:
            return k.split(":", 1)[0]
        return k.rsplit("_", 1)[0]

    def _apply(selector):
        for k, v in state.items():
            w = _resolve(k)
            if w is None or _tname(w) != _expected_type(k):
                continue
            if selector(w):
                _set(w, v)

    _apply(lambda w: isinstance(w, (QtWidgets.QComboBox, QtWidgets.QCheckBox)))
    _apply(lambda w: isinstance(w, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox,
                                    QtWidgets.QDateEdit, QtWidgets.QLineEdit)))

    if missing is not None:
        for k in state:
            if k in RETIRED:
                continue
            w = _resolve(k)
            if w is None:
                missing.append(f"{type(page).__name__}.{k}")
            elif _tname(w) != _expected_type(k):
                missing.append(f"{type(page).__name__}.{k} (type mismatch)")


def collect(win):
    """Snapshot of the window's input state."""
    active_pages = win.loaded_pages() if hasattr(win, "loaded_pages") else list(win.pages)
    cur = win.current_page() if hasattr(win, "current_page") else None
    cur_name = type(cur).__name__ if cur is not None else ""
    nav_idx = int(win.index_of_page(cur)) if (cur is not None and hasattr(win, "index_of_page")) else (
        int(win.pages.index(cur)) if cur is not None else int(win.nav.currentRow()))
    data = {
        "schema": SCHEMA,
        "saved_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nav_row": nav_idx,
        "page": cur_name,
        "pages": {type(p).__name__: collect_page_state(p) for p in active_pages},
        "chosen": {type(p).__name__: p.selection() for p in active_pages if p.selection() is not None},
    }
    res = []
    for p in active_pages:
        for job, rec in getattr(p, "_jobs", {}).items():
            upd = p.session_payload(job) if hasattr(p, "session_payload") else None
            if upd is not None:
                from . import results as _results
                k = _results.store(job, rec["kw"], upd)
                rec["key"] = k or rec.get("key")
            if rec.get("key"):
                from .provenance import _jsonable
                res.append(dict(page=type(p).__name__, job=job, key=rec["key"], callback=rec["cb"],
                                seq=rec.get("seq", 0), kw=_jsonable(rec["kw"])))
    data["results"] = res
    try:
        from .. import __version__ as _v                       # noqa: F401
        data["app_version"] = str(_v)
    except Exception:                                          # pragma: no cover
        pass
    return data


def apply(win, data):
    """Restore a snapshot; returns a list of keys that could not be applied."""
    missing = []
    pages = data.get("pages", {})
    pmap = getattr(win, "page", {})
    for pname, state in pages.items():
        if state and pname in pmap:
            apply_page_state(pmap[pname], state, missing)
    for pname, value in data.get("chosen", {}).items():
        if pname in pmap:
            pmap[pname].restore_selection(value)
    loaded = win.loaded_pages() if hasattr(win, "loaded_pages") else list(win.pages)
    for p in loaded:                      # results belong to the inputs they came from
        p.__dict__.pop("_jobs", None)
    if data.get("results") and hasattr(win, "replay_results"):
        done, lost = win.replay_results(data["results"])
        if lost:
            missing.append(f"{lost} kept result(s) not found in the cache (recompute them)")
        # a redrawn result resets dependent inputs (member, Jacobi constant): restore them again
        for pname, state in pages.items():
            if state and pname in pmap and getattr(pmap[pname], "_jobs", None):
                apply_page_state(pmap[pname], state)
    name, nav = data.get("page"), data.get("nav_row")
    if name in getattr(win, "page", {}):
        win.show_page(win.page[name])
    elif isinstance(nav, int) and 0 <= nav < len(win.pages):
        win.show_page(win.pages[nav])
    return missing


def _autosave_path():
    from .. import cache
    return cache.ROOT.parent / "autosave.halo.json"


AUTOSAVE = _autosave_path()


def autosave(win):
    """Write the session to AUTOSAVE (inputs, kept results); errors are ignored."""
    try:
        AUTOSAVE.parent.mkdir(parents=True, exist_ok=True)
        tmp = AUTOSAVE.with_suffix(".tmp")
        tmp.write_text(json.dumps(collect(win), indent=1), encoding="utf-8")
        tmp.replace(AUTOSAVE)
        return AUTOSAVE
    except Exception:  # noqa: BLE001
        return None


def save(win, path):
    path = Path(path)
    data = collect(win)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def load(win, path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    schema = data.get("schema", "")
    warn = []
    if not schema.startswith("halo-session/"):
        warn.append(f"not a mission-design session file (schema: {schema!r})")
    missing = apply(win, data)
    return dict(path=str(path), schema=schema, saved_at=data.get("saved_at", ""),
                missing=missing, warnings=warn)
