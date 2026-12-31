"""Command line of Halo.

    halo kernels status | verify | fetch
    halo models list | fetch juice    3D models from ESA
    halo validate          compare results with numbers printed in papers
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import __version__, spice
from .net import open_url

KERNEL_URLS = {
    "naif0012.tls": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/naif0012.tls",
    "pck00011.tpc": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc",
    "de440s.bsp": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp",
    # moon tours (optional, fetched by name): JUICE reference trajectory CReMA 5.2
    # and the Galilean moon ephemeris and GM set it was designed on (ESA SPICE Service)
    "tours/juice_crema_5_2_v01.bsp": "https://spiftp.esac.esa.int/data/SPICE/JUICE/kernels/spk/juice_crema_5_2_v01.bsp",
    "tours/noe-5-2023_20200101_20500101.bsp": "https://spiftp.esac.esa.int/data/SPICE/JUICE/kernels/spk/noe-5-2023_20200101_20500101.bsp",
    "tours/gm_noe2023_v01.tpc": "https://spiftp.esac.esa.int/data/SPICE/JUICE/kernels/pck/gm_noe2023_v01.tpc",
}


SHA256 = {
    "naif0012.tls": "678e32bdb5a744117a467cd9601cd6b373f0e9bc9bbde1371d5eee39600a039b",
    "pck00011.tpc": "3dff7b1dbeceaa01f25467767d3fa25816051c85d162d1edf04acb310ee28bb1",
    "de440s.bsp": "c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _known_hashes(kdir: Path) -> dict:
    p = Path(kdir) / "SHA256SUMS.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def fetch_kernels(names, dest=None, progress=None) -> list[Path]:
    """Download kernels by name (keys of KERNEL_URLS) into `dest`, the kernel folder by default.

    `progress(name, done, total)` is called during the download, in bytes; if it returns False the download
    stops. A file appears under its name only when it is complete and has the right checksum."""
    kdir = Path(dest) if dest else spice.KERNEL_DIR
    kdir.mkdir(parents=True, exist_ok=True)
    out = []
    for name in names:
        dst = kdir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        try:
            with open_url(KERNEL_URLS[name]) as r, part.open("wb") as f:
                total, done = int(r.headers.get("Content-Length") or 0), 0
                while chunk := r.read(1 << 18):
                    f.write(chunk)
                    done += len(chunk)
                    if progress is not None and progress(name, done, total) is False:
                        return out
            if total and done != total:
                raise OSError(f"{name}: {done} of {total} bytes received")
            known, got = SHA256.get(name), _sha256(part)
            if known and got != known:
                raise OSError(f"{name}: the checksum of the download is not the expected one")
            part.replace(dst)
        finally:
            part.unlink(missing_ok=True)
        manifest = {**_known_hashes(kdir), name: got}
        (kdir / "SHA256SUMS.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        out.append(dst)
    return out


def _cmd_kernels(args) -> int:
    kdir = Path(args.dir) if args.dir else spice.KERNEL_DIR
    if args.action == "status":
        print(f"Kernel directory: {kdir}")
        for name in spice.DEFAULT_KERNELS:
            p = kdir / name
            if p.is_file():
                mb = p.stat().st_size / (1024 * 1024)
                print(f"  [OK]   {name:18s} {mb:8.2f} MB")
            else:
                print(f"  [MISS] {name}")
        return 0
    if args.action == "verify":
        manifest = {**SHA256, **_known_hashes(kdir)}
        ok = True
        for name in sorted(set(spice.DEFAULT_KERNELS) | set(manifest.keys())):
            p = kdir / name
            if not p.is_file():
                print(f"MISSING {name}")
                ok = False
                continue
            dig = _sha256(p)
            exp = manifest.get(name)
            if exp and exp != dig:
                print(f"MISMATCH {name}: expected {exp[:12]} got {dig[:12]}")
                ok = False
            else:
                print(f"OK {name} {dig[:16]}")
        return 0 if ok else 2
    if args.action == "fetch":
        for name in args.names or list(spice.DEFAULT_KERNELS):
            if name not in KERNEL_URLS:
                print(f"Unknown kernel {name!r}; known: {', '.join(KERNEL_URLS)}", file=sys.stderr)
                return 2
            if (kdir / name).is_file() and not args.force:
                print(f"Already present: {kdir / name}")
                continue
            print(f"Downloading {KERNEL_URLS[name]}")
            try:
                fetch_kernels([name], kdir)
            except OSError as e:
                print(f"{name} could not be downloaded: {e}", file=sys.stderr)
                return 1
        return 0
    return 1


def _cmd_validate(args) -> int:
    from . import checks
    n = known = bad = 0
    for key in checks.CHECKS:
        print(f"\n{checks.CHECKS[key].title}")
        for r in checks.run(key):
            n += 1
            known += bool(r.known and not r.ok)
            bad += not r.ok and not r.known
            print(f"  {r.quantity:44s} published {r.published:<16.10g} here {r.halo:<16.10g} difference {r.halo - r.published:+.2e} allowed {r.tol:.1e}"
                  + ("" if r.ok else "  LARGER THAN ALLOWED" + (", as stated in docs/validation.md" if r.known else "")))
    print(f"\n{n - bad - known} of {n} numbers agree within the allowed difference" + (f"; {known} do not, as stated in docs/validation.md" if known else "")
          + (f"; {bad} DIFFER UNEXPECTEDLY" if bad else ""))
    return int(bad > 0)


def _cmd_models(args) -> int:
    from . import esa_models as E
    if args.action == "list" or not args.names:
        for k, m in E.MODELS.items():
            print(f"{k:18s} {m[3]:4d} MB   {'on this computer' if E.path(k).is_file() else 'not downloaded'}")
        print(f"From ESA's SciFleet, {E.BASE.rsplit('/', 1)[0]}. halo models fetch NAME downloads one to {E.MODEL_DIR}")
        return 0
    unknown = [k for k in args.names if k not in E.MODELS]
    if unknown:
        print(f"ESA has no model of {', '.join(unknown)}. Choose from {', '.join(E.MODELS)}", file=sys.stderr)
        return 2
    for k in args.names:
        print(f"{k}: downloading {E.MODELS[k][3]} MB from ESA")
        print(f"{k}: {E.fetch(k)}")
    return 0


def main(argv=None) -> int:
    # Windows consoles default to a legacy code page: print Δ, °, ν and the like as UTF-8
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="halo", description="Halo command line")
    ap.add_argument("--version", action="version", version=f"halo {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    pk = sub.add_parser("kernels", help="SPICE kernels: what is there, are the files intact, download")
    pk.add_argument("action", choices=["status", "verify", "fetch"])
    pk.add_argument("names", nargs="*")
    pk.add_argument("--dir", default="")
    pk.add_argument("--force", action="store_true")
    pk.set_defaults(fn=_cmd_kernels)

    pm = sub.add_parser("models", help="ESA's 3D models of its spacecraft: which there are, download")
    pm.add_argument("action", choices=["list", "fetch"])
    pm.add_argument("names", nargs="*", help="spacecraft, as in the list")
    pm.set_defaults(fn=_cmd_models)

    pv = sub.add_parser("validate", help="Compare results with numbers printed in papers")
    pv.set_defaults(fn=_cmd_validate)

    args = ap.parse_args(argv)
    if not hasattr(args, "fn"):
        ap.print_help()
        return 0
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
