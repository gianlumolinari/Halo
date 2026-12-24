"""Client for the JPL SSD/CNEOS APIs (ssd-api.jpl.nasa.gov).

Fair use is built in: one request at a time (a process-wide lock, no
parallel requests), every response cached on disk with its query and
retrieval date, a pause and another try when the service is busy (HTTP
503), a User-Agent naming the product and version, and a check of
the response signature and of HTTP-200 replies that carry a warning or no
data. Set HALO_CONTACT to add a contact address to the User-Agent.
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import warnings
from pathlib import Path

from . import __version__

BASE = "https://ssd-api.jpl.nasa.gov"
BASES = {"horizons": "https://ssd.jpl.nasa.gov/api"}   # Horizons lives on ssd.jpl.nasa.gov
CACHE_DIR = Path(os.environ.get("HALO_CACHE") or os.environ.get("MDAPP_CACHE") or Path.home() / ".cache" / "halo")
_LOCK = threading.Lock()
_SESSION = None
_MIN_INTERVAL = 1.0      # seconds between uncached requests
_last = [0.0]

# Known API format versions; a different version triggers a warning
KNOWN_VERSIONS = {"sbdb_query": "1.0", "sbdb": "1.3", "periodic_orbits": "1.0", "mdesign": "1.1",
                  "nhats": "1.0", "cad": "1.5", "horizons": "1.2"}


class JPLError(RuntimeError):
    pass


def _session():
    global _SESSION
    if _SESSION is None:
        import requests_cache
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _SESSION = requests_cache.CachedSession(str(CACHE_DIR / "jpl_api"), backend="sqlite",
                                                expire_after=-1, allowable_codes=(200,),
                                                stale_if_error=True)
        ua = f"halo/{__version__} (mission design research tool)"
        contact = os.environ.get("HALO_CONTACT") or os.environ.get("MDAPP_CONTACT")
        if contact:
            ua = f"halo/{__version__} ({contact})"
        _SESSION.headers["User-Agent"] = ua
    return _SESSION


def get(api: str, params: dict | None = None, *, refresh: bool = False, timeout: float = 120.0) -> dict:
    """GET {BASE}/{api}.api with params; returns parsed JSON (cached)."""
    url = f"{BASES.get(api, BASE)}/{api}.api"
    params = {k: v for k, v in (params or {}).items() if v is not None}
    with _LOCK:
        s = _session()
        for pause in (2.0, 5.0, 15.0, None):              # 503: busy, or another program asks at the same time
            resp = s.get(url, params=params, timeout=timeout, **(dict(force_refresh=True) if refresh else {}))
            if not getattr(resp, "from_cache", False):
                wait = _MIN_INTERVAL - (time.time() - _last[0])
                if wait > 0:
                    time.sleep(wait)
                _last[0] = time.time()
            if resp.status_code != 503 or pause is None:
                break
            time.sleep(pause)
    if resp.status_code != 200:
        raise JPLError(f"{api}: HTTP {resp.status_code}: {resp.text[:300]}")
    try:
        data = resp.json()
    except json.JSONDecodeError as e:
        raise JPLError(f"{api}: non-JSON response: {resp.text[:300]}") from e
    sig = data.get("signature", {})
    ver = sig.get("version")
    if ver and api in KNOWN_VERSIONS and ver != KNOWN_VERSIONS[api]:
        warnings.warn(f"JPL {api} API version {ver} (client written for {KNOWN_VERSIONS[api]})")
    for key in ("warning", "warnings", "message"):
        if key in data and data[key]:
            warnings.warn(f"JPL {api}: {data[key]}")
    if "error" in data:
        raise JPLError(f"{api}: {data['error']}")
    data.setdefault("_query", {"api": api, "params": params})
    data.setdefault("_retrieved", resp.headers.get("Date", ""))
    return data


# ---------------------------------------------------------------- endpoints
def periodic_orbits(sys="earth-moon", family="halo", libr=None, branch=None, **kw) -> dict:
    """Three-Body Periodic Orbits catalogue (states in nondimensional units)."""
    return get("periodic_orbits", dict(sys=sys, family=family, libr=libr, branch=branch, **kw))


def sbdb(sstr: str, **kw) -> dict:
    """Single small-body record (orbit, physical parameters, close approaches)."""
    p = {"sstr": sstr, "phys-par": 1, "full-prec": 1}
    p.update(kw)
    return get("sbdb", p)


def sbdb_query(fields, sb_cdata=None, limit=None, **kw) -> dict:
    """Catalogue query. fields: list of field names; sb_cdata: constraint dict
    in the SBDB filter syntax, e.g. {"AND": ["a|LT|1.5", "e|LT|0.2"]}."""
    p = {"fields": ",".join(fields), "limit": limit, "full-prec": 1}
    if sb_cdata is not None:
        p["sb-cdata"] = json.dumps(sb_cdata, separators=(",", ":"))
    p.update(kw)
    return get("sbdb_query", p)


def mdesign(**kw) -> dict:
    """SB Mission Design: mode A (accessible targets), Q (stored options),
    M (porkchop grid), T (objects near a heliocentric orbit)."""
    return get("mdesign", kw)


def nhats(**kw) -> dict:
    return get("nhats", kw)


def cad(**kw) -> dict:
    return get("cad", kw)


def horizons_spk(command: str, start: str, stop: str, out: Path, **kw) -> Path:
    """Download a binary SPK for a small body via Horizons (EPHEM_TYPE=SPK)."""
    p = dict(format="json", COMMAND=f"'{command}'", EPHEM_TYPE="SPK", OBJ_DATA="NO",
             START_TIME=f"'{start}'", STOP_TIME=f"'{stop}'")
    p.update(kw)
    data = get("horizons", p)
    if "spk" not in data:
        raise JPLError(f"Horizons returned no SPK: {data.get('result', '')[:500]}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(data["spk"]))
    return out


def horizons_vectors(command: str, start: str, stop: str, step: str = "1 d", center: str = "500@10",
                     ref_plane: str = "ECLIPTIC"):
    """Horizons state vectors (TDB, km, km/s). Returns (jd_tdb (n,), states (n, 6))."""
    import numpy as np
    p = dict(format="json", COMMAND=f"'{command}'", EPHEM_TYPE="VECTORS", OBJ_DATA="NO", CENTER=f"'{center}'",
             START_TIME=f"'{start}'", STOP_TIME=f"'{stop}'", STEP_SIZE=f"'{step}'", REF_PLANE=ref_plane,
             REF_SYSTEM="ICRF", VEC_TABLE="2", OUT_UNITS="KM-S", CSV_FORMAT="YES", TIME_TYPE="TDB",
             VEC_LABELS="NO")
    res = get("horizons", p)["result"]
    if "$$SOE" not in res:
        raise JPLError(f"Horizons vectors: {res[:500]}")
    body = res.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    jd, X = [], []
    for line in body:
        f = [c.strip() for c in line.split(",") if c.strip()]
        jd.append(float(f[0]))
        X.append([float(v) for v in f[2:8]])
    return np.array(jd), np.array(X)


def table(data: dict, fields_key="fields", rows_key="data"):
    """JPL list-of-lists replies as a list of dicts."""
    f = data.get(fields_key) or []
    return [dict(zip(f, row)) for row in data.get(rows_key) or []]
