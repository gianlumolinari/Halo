"""Computed results kept with a session (safe, pickle-free).

Each worker result a page draws is stored under ``~/.cache/halo/results/gui/``
using ``halo.safe_io`` (JSON manifest + NumPy arrays with ``allow_pickle=False``),
keyed by job name, inputs, code digest, and loaded kernel SHA-256 hashes.
Keys are strictly validated as hex digests so opening an untrusted session
file can never traverse paths or execute arbitrary code.
"""
from __future__ import annotations

import os
from pathlib import Path

from .. import cache, safe_io

ROOT = cache.ROOT / "gui"
MAX_BYTES = 300 * 1024 * 1024
EXT = cache.EXT


def _path(k: str) -> Path:
    cache.validate_key(k)
    p = (ROOT / f"{k}{EXT}").resolve()
    base = ROOT.resolve()
    if p.parent != base:
        raise ValueError(f"cache key escapes root: {k!r}")
    return p


def key(name, kw):
    return cache.key(dict(job=name, kw=kw), kernels=True)


def store(name, kw, payload):
    """Persist `payload` safely; returns its key, or None if too large or unsupported."""
    try:
        blob = safe_io.dumps(payload)
    except Exception:  # noqa: BLE001
        return None
    if len(blob) > MAX_BYTES:
        return None
    k = key(name, kw)
    p = _path(k)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(EXT + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(p)
    cache.prune(cache.ROOT)
    return k


def exists(k) -> bool:
    try:
        return _path(k).is_file()
    except ValueError:
        return False


def load(k):
    p = _path(k)
    val = safe_io.load(p)
    try:
        os.utime(p, None)
    except OSError:
        pass
    return val
