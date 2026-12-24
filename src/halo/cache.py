"""Hash-keyed, reproducible, pickle-free result cache.

Expensive results (families, manifolds, optimiser runs, porkchops) are keyed
by a hash of their inputs: model, parameters, loaded kernel SHA-256 hashes,
and code/build digest, and stored under ``~/.cache/halo/results/<kind>/<hash>.mdc``.
"""
from __future__ import annotations

import datetime as _dt
from functools import lru_cache
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from . import __version__, safe_io

ROOT = Path(os.environ.get("HALO_CACHE") or os.environ.get("MDAPP_CACHE") or Path.home() / ".cache" / "halo") / "results"
MAX_TOTAL_BYTES = int(os.environ.get("HALO_CACHE_MAX_BYTES") or os.environ.get("MDAPP_CACHE_MAX_BYTES") or str(2 * 1024 * 1024 * 1024))
_KEY_RE = re.compile(r"^[0-9a-f]{16,64}$")
EXT = ".mdc"


def validate_key(k: str) -> str:
    if not isinstance(k, str) or not _KEY_RE.match(k):
        raise ValueError(f"invalid cache key: {k!r}")
    return k


@lru_cache(maxsize=1)
def code_digest() -> str:
    """Version + git HEAD (if editable checkout) + compiled kernel mtime/size."""
    parts = [str(__version__)]
    try:
        repo = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
                             capture_output=True, text=True, timeout=3)
        if out.returncode == 0 and out.stdout.strip():
            parts.append(out.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import _kernels
        st = Path(_kernels.__file__).stat()
        parts.append(f"k:{st.st_size}:{st.st_mtime_ns}")
    except Exception:  # noqa: BLE001
        pass
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


def key(inputs: dict, kernels: bool = True) -> str:
    d = dict(inputs=inputs, version=__version__, code=code_digest())
    if kernels:
        from . import spice
        d["kernels"] = spice.kernel_hash()
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=_default).encode()).hexdigest()[:20]


def prune(root: Path | None = None, max_bytes: int | None = None) -> int:
    """Evict least-recently-used cache entries under `root` until total <= max_bytes."""
    base = Path(root) if root is not None else ROOT
    limit = MAX_TOTAL_BYTES if max_bytes is None else int(max_bytes)
    if not base.is_dir() or limit <= 0:
        return 0
    files = []
    total = 0
    for p in base.rglob(f"*{EXT}"):
        try:
            st = p.stat()
            files.append((st.st_mtime, st.st_size, p))
            total += st.st_size
        except OSError:
            pass
    if total <= limit:
        return 0
    files.sort(key=lambda x: x[0])
    removed = 0
    for _, sz, p in files:
        if total <= limit:
            break
        try:
            p.unlink(missing_ok=True)
            p.with_suffix(".json").unlink(missing_ok=True)
            total -= sz
            removed += 1
        except OSError:
            pass
    return removed


def memo(kind: str, inputs: dict, compute, refresh: bool = False, kernels: bool = True):
    if not re.match(r"^[A-Za-z0-9_.-]+$", kind):
        raise ValueError(f"invalid cache kind: {kind!r}")
    k = key(inputs, kernels)
    path = ROOT / kind / f"{k}{EXT}"
    if path.exists() and not refresh:
        try:
            val = safe_io.load(path)
            os.utime(path, None)
            return val
        except Exception:  # noqa: BLE001 (corrupt or schema-changed entry -> recompute)
            pass
    out = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_io.save(path, out)
    (path.with_suffix(".json")).write_text(json.dumps(
        dict(kind=kind, inputs=inputs, version=__version__, code=code_digest()),
        default=_default, indent=1), encoding="utf-8")
    prune(ROOT)
    return out


def clear(kind: str | None = None):
    """Move cached results to the system Trash where possible (timestamped)."""
    import shutil
    if kind is not None and not re.match(r"^[A-Za-z0-9_.-]+$", kind):
        raise ValueError(f"invalid cache kind: {kind!r}")
    target = ROOT / kind if kind else ROOT
    if not target.exists():
        return
    trash = Path.home() / ".Trash"
    if trash.exists():
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = trash / f"halo-cache-{target.name}-{stamp}"
        shutil.move(str(target), str(dest))
    else:
        shutil.rmtree(target)
