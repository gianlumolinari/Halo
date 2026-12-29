"""Provenance of a result, plot export with a JSON sidecar, and "Copy as
Python" snippets that reproduce a computation outside the app.

A sidecar records what produced a figure: the page and its inputs, the app
version and git commit, the loaded SPICE kernels (name, size, SHA-256 for
kernels under 200 MB) and the time of export.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]          # the checkout (editable install)


@lru_cache(maxsize=1)
def git_commit():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                             text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


@lru_cache(maxsize=64)
def _sha256(path, size, mtime):                    # size/mtime in the key: recomputed when the file changes
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kernels():
    from .. import spice
    out = []
    for k in spice.loaded():
        p = Path(k)
        if not p.is_file():
            continue
        st = p.stat()
        rec = dict(name=p.name, size=st.st_size)
        if st.st_size < 200e6:
            rec["sha256"] = _sha256(str(p), st.st_size, st.st_mtime)
        out.append(rec)
    return out


def record(page=None, extra=None):
    """Provenance dictionary for the current state of `page`."""
    from .. import __version__
    from . import session
    d = dict(schema="halo-provenance/v1",
             exported_at=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             app_version=str(__version__), git_commit=git_commit(), kernels=kernels())
    if page is not None:
        d["page"] = type(page).__name__
        d["page_title"] = getattr(page, "title", "")
        d["inputs"] = session.collect_page_state(page)
        last = getattr(page, "_jobs", None)
        if last:
            name, kw = list(last.items())[-1][0], list(last.items())[-1][1]["kw"]
            d["last_computation"] = dict(job=name, inputs=_jsonable(kw))
    if extra:
        d.update(extra)
    return d


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return repr(o)


def page_of(widget):
    from .common import Page
    w = widget
    while w is not None and not isinstance(w, Page):
        w = w.parentWidget()
    return w


# ------------------------------------------------------------ plot export
def plot_curves(plot):
    """[(name, x, y)] of the data items in a pyqtgraph PlotWidget/PlotItem."""
    pi = plot.getPlotItem() if hasattr(plot, "getPlotItem") else plot
    out = []
    for k, it in enumerate(pi.listDataItems()):
        x, y = it.getData()
        if x is None or len(x) == 0:
            continue
        out.append((it.name() or f"series {k + 1}", np.asarray(x, float), np.asarray(y, float)))
    return out


def write_csv(plot, path):
    pi = plot.getPlotItem() if hasattr(plot, "getPlotItem") else plot
    xl = pi.getAxis("bottom").labelText or "x"
    yl = pi.getAxis("left").labelText or "y"
    lines = [f"# {pi.titleLabel.text}", "series,x,y", f"# x: {xl}; y: {yl}"]
    for name, x, y in plot_curves(plot):
        nm = name.replace(",", ";")
        lines += [f"{nm},{a!r},{b!r}" for a, b in zip(x.tolist(), y.tolist()) if np.isfinite(a) and np.isfinite(b)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


class _light:
    """Temporarily give a plot a white background with dark axes and title
    (curves keep their colours; a light yellow is darkened for contrast)."""

    def __init__(self, plot):
        self.plot = plot

    def __enter__(self):
        import pyqtgraph as pg
        pw, pi = self.plot, self.plot.getPlotItem()
        self.saved = dict(bg=pw.backgroundBrush(), title=pi.titleLabel.text, axes={}, pens={})
        pw.setBackground("w")
        for name in ("bottom", "left", "top", "right"):
            ax = pi.getAxis(name)
            self.saved["axes"][name] = (ax.pen(), ax.textPen())
            ax.setPen(pg.mkPen("k"))
            ax.setTextPen(pg.mkPen("k"))
        pi.setTitle(pi.titleLabel.text, color="k", size="10pt")
        for it in pi.listDataItems():
            pen = it.opts.get("pen")
            if pen is not None and not isinstance(pen, (tuple, list)):
                qp = pg.mkPen(pen)
                c = qp.color()
                if c.lightness() > 150:                  # pale colours vanish on white: darken them
                    self.saved["pens"][it] = qp
                    qp2 = pg.mkPen(qp)
                    qp2.setColor(c.darker(170))
                    it.setPen(qp2)
        return self

    def __exit__(self, *exc):
        pw, pi = self.plot, self.plot.getPlotItem()
        pw.setBackground(self.saved["bg"])
        for name, (p_, tp) in self.saved["axes"].items():
            ax = pi.getAxis(name)
            ax.setPen(p_)
            ax.setTextPen(tp)
        pi.setTitle(self.saved["title"], color=(210, 215, 225), size="10pt")
        for it, qp in self.saved["pens"].items():
            it.setPen(qp)
        return False


def export_plot(plot, path, page=None, light=False):
    """Write the plot to `path` (.png, .svg or .csv) and the sidecar
    `<path>.provenance.json`; light=True writes it on a white background
    (for print). Returns the list of files written."""
    if light and hasattr(plot, "getPlotItem") and Path(path).suffix.lower() != ".csv":
        with _light(plot):
            return export_plot(plot, path, page, light=False)
    import pyqtgraph.exporters as ex
    path = Path(path)
    pi = plot.getPlotItem() if hasattr(plot, "getPlotItem") else plot
    suf = path.suffix.lower()
    if suf == ".csv":
        write_csv(plot, path)
    elif suf == ".svg":
        ex.SVGExporter(pi).export(str(path))
    else:
        if suf != ".png":
            path = path.with_suffix(".png")
        e = ex.ImageExporter(pi)
        e.parameters()["width"] = max(1600, int(pi.width()))
        e.export(str(path))
    side = path.with_name(path.name + ".provenance.json")
    rec = record(page if page is not None else page_of(plot),
                 dict(figure=dict(file=path.name, title=pi.titleLabel.text,
                                  x_label=pi.getAxis("bottom").labelText, y_label=pi.getAxis("left").labelText,
                                  series=[n for n, *_ in plot_curves(plot)])))
    side.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    return [path, side]


def install_export_action(plot):
    """Add 'Export with provenance…' and 'Export for print (light)…' to the
    plot's right-click menu."""
    from PySide6 import QtWidgets
    vb = plot.getPlotItem().getViewBox()

    def run(light=False):
        start = str(Path.home() / (("".join(c if c.isalnum() else "_" for c in (plot.getPlotItem().titleLabel.text
                                                                                 or "plot"))[:60]) + ".png"))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(plot, "Export plot with provenance", start,
                                                        "PNG image (*.png);;SVG (*.svg);;CSV data (*.csv)")
        if not path:
            return
        files = export_plot(plot, path, light=light)
        page = page_of(plot)
        if page is not None:
            page.win.log("exported " + ", ".join(str(f) for f in files))
    act = vb.menu.addAction("Export with provenance…")
    act.triggered.connect(lambda: run(False))
    act2 = vb.menu.addAction("Export for print (light)…")
    act2.triggered.connect(lambda: run(True))
    return act


# ------------------------------------------------------------ Copy as Python
def _py(v):
    if isinstance(v, np.ndarray):
        return f"np.array({v.tolist()!r})"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k!r}: {_py(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple)):
        body = ", ".join(_py(x) for x in v)
        return f"[{body}]" if isinstance(v, list) else f"({body}{',' if len(v) == 1 else ''})"
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return repr(v.item())
    return repr(v)


def job_snippet(name, kw, page_title=""):
    """Python that reruns a worker job outside the app; `out` is the payload
    the page drew."""
    from ..workflows import BodySet
    pre, items = "", {}
    for k, v in kw.items():
        if isinstance(v, BodySet):              # small bodies are looked up again by their JPL designation
            pre += "bodies = W.BodySet()\n" + "".join(f"bodies.add(W.resolve_target({(b.des or b.spkid)!r}))      # {b.name}\n" for b in v.small.values())
            items[k] = "bodies"
        else:
            items[k] = _py(v).replace("MGASpec(", "W.MGASpec(").replace("StarSpec(", "star.StarSpec(")
    args = ",\n    ".join(f"{k}={v}" for k, v in items.items())
    post = ("for s in out[\"solutions\"]:\n    print(s.get(\"launch_date\", s.get(\"launch\")), s.get(\"arrival_date\", s.get(\"arrival\")), \"onboard\", "
            "round(s[\"dv_total\"] if \"dv_total\" in s else s[\"best\"][\"dv_loi\"], 4), \"km/s\")\n") if name in (
                "design_mga", "launch_window_scan", "dv_tof_tradeoff", "moon_transfer_job", "star_search_job") else ""
    if name == "star_search_job":
        post = post.replace("print(", "print(\"-\".join(s[\"sequence\"]), ", 1)
    return (f"# {page_title}: the last computation of the page, with the Halo library\n"
            "import numpy as np\n"
            f"from halo import {'star, ' if name == 'star_search_job' else ''}workflows as W\n\n"
            f"{pre}out = W.{name}(\n    {args},\n)\n{post}")


# ------------------------------------------------------------ notebook export
def _cell(kind, text):
    c = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def session_notebook(win, pages=None):
    """Jupyter notebook (nbformat 4 dict) with one section per page that has a result: its inputs and its Python script."""
    from .code_export import NothingToShow, code_for
    head = record()
    cells = [_cell("markdown", f"# Halo session\n\nExported {head['exported_at']}, Halo {head['app_version']}.")]
    n = 0
    for p in pages or win.pages:
        if type(p).__name__ != "OrbitBasicsPage" and not getattr(p, "_jobs", None):
            continue
        try:
            c = code_for(p)
        except NothingToShow:
            continue
        rec = record(p)
        cells.append(_cell("markdown", f"## {p.title}: {c.title}\n\n{c.note}\n\nInputs on the page:\n\n```json\n"
                                       + json.dumps(rec.get("inputs", {}), indent=1, default=str) + "\n```"))
        cells.append(_cell("code", c.python or c.halo))
        n += 1
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
              metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                            language_info=dict(name="python"), halo_provenance=head))
    for k, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{k}"
    return nb, n


def write_notebook(win, path):
    nb, n = session_notebook(win)
    Path(path).write_text(json.dumps(nb, indent=1, default=str), encoding="utf-8")
    return n
