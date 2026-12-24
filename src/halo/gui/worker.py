"""Background computations in a separate process with cooperative cancellation.

Jobs run one at a time in a persistent spawn worker process (imports stay warm
between jobs). Cancelling first signals a shared `mp.Event` so services that
accept `cancel=` can unwind cleanly without corrupting SQLite/HDF5 writes; if
the worker does not respond within `grace_s`, it is killed and restarted.
"""
from __future__ import annotations

import inspect
import itertools
import multiprocessing as mp
import queue
import time
import traceback


def _serve(tasks, results, cancel_ev):
    from .. import workflows
    while True:
        try:
            job = tasks.get(timeout=5.0)
        except queue.Empty:
            parent = mp.parent_process()
            if parent is not None and not parent.is_alive():
                return                       # the app has ended without closing its worker
            continue
        if job is None:
            return
        cancel_ev.clear()
        jid, name, kwargs = job
        try:
            fn = getattr(workflows, name)
            call_kw = dict(kwargs)
            sig = inspect.signature(fn)
            if "progress" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                call_kw["progress"] = lambda msg, j=jid: results.put(("progress", j, str(msg)))
            if "cancel" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                call_kw["cancel"] = cancel_ev.is_set
            out = fn(**call_kw)
            if cancel_ev.is_set():
                results.put(("error", jid, "cancelled"))
            else:
                results.put(("done", jid, out))
        except workflows.Cancelled:
            results.put(("error", jid, "cancelled"))
        except Exception:  # noqa: BLE001
            results.put(("error", jid, traceback.format_exc()))


class JobServer:
    """submit(name, **kwargs) -> job id; poll() -> list of (kind, id, payload)."""

    def __init__(self, grace_s: float = 0.75):
        self.ctx = mp.get_context("spawn")
        self._ids = itertools.count(1)
        self.current = None
        self.grace_s = float(grace_s)
        self._start()

    def _start(self):
        self.tasks, self.results = self.ctx.Queue(), self.ctx.Queue()
        self.cancel_ev = self.ctx.Event()
        self.proc = self.ctx.Process(target=_serve, args=(self.tasks, self.results, self.cancel_ev), daemon=True)
        self.proc.start()

    def submit(self, name, **kwargs):
        jid = next(self._ids)
        self.current = jid
        self.tasks.put((jid, name, kwargs))
        return jid

    def poll(self):
        if self.results is None:
            return []
        out = []
        while True:
            try:
                out.append(self.results.get_nowait())
            except (queue.Empty, OSError, ValueError):
                break
        for kind, jid, _ in out:
            if kind in ("done", "error") and jid == self.current:
                self.current = None
        return out

    @property
    def busy(self):
        return self.current is not None

    def _release_handles(self):
        for q in (getattr(self, "tasks", None), getattr(self, "results", None)):
            if q is not None:
                try:
                    q.close()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    q.cancel_join_thread()
                except Exception:  # noqa: BLE001
                    pass
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                if proc.is_alive():
                    proc.kill()
                    proc.join(2)
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.close()
            except Exception:  # noqa: BLE001
                pass
        self.tasks = self.results = self.cancel_ev = self.proc = None

    def cancel(self):
        """Request cooperative cancellation; kill and restart if unresponsive."""
        jid, self.current = self.current, None
        if jid is None or self.proc is None or not self.proc.is_alive():
            return jid
        self.cancel_ev.set()
        deadline = time.monotonic() + self.grace_s
        while time.monotonic() < deadline and self.proc.is_alive():
            try:
                kind, rid, _ = self.results.get(timeout=0.05)
                if rid == jid and kind in ("done", "error"):
                    self.cancel_ev.clear()
                    return jid
            except queue.Empty:
                continue
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(2)
        self._release_handles()
        self._start()
        return jid

    def close(self):
        if self.proc is None and self.tasks is None and self.results is None:
            return
        try:
            if self.cancel_ev is not None:
                self.cancel_ev.set()
            if self.tasks is not None:
                try:
                    self.tasks.put(None)
                except (OSError, ValueError):
                    pass
            if self.proc is not None and self.proc.is_alive():
                self.proc.join(1)
        finally:
            self._release_handles()
