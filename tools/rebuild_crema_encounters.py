"""Rebuild the offline SPICE comparison for the Moon tours page."""
import json
from pathlib import Path
import numpy as np
from halo import spice, tours

files = [spice.kernel_path(k) for k in ("naif0012.tls", "tours/noe-5-2023_20200101_20500101.bsp",
                                       "tours/juice_crema_5_2_v01.bsp")]


def build(hours):
    rows = tours.classify_legs(tours.flybys_from_spk(files, -28, "JUPITER", "2031-07-01", "2034-12-01",
                                                  offset=hours*3600, alt_max=60000., details=True))
    for r in rows:
        for k in ("pump_in","pump_out","crank_in","crank_out","turn"):
            r[k] = np.degrees(r[k])
        r["residual"] = 100*(r["period_patched"]/r["period_spk"]-1)
        for k,v in r.items():
            if isinstance(v,np.ndarray):
                r[k]=v.tolist()
            elif isinstance(v,float) and not np.isfinite(v):
                r[k]=None
    return rows


if __name__ == "__main__":
    result = {h: build(h) for h in (12,24,48)}
    (Path(__file__).resolve().parents[1]/"src/halo/data/crema_encounters.json").write_text(
        json.dumps(result, allow_nan=False, indent=1))
