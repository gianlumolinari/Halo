"""Download of the SPICE kernels: at first launch, from the command line, and when it fails."""
import functools
import hashlib
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from halo import cli, spice


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Two small files on a local web server in place of NAIF's."""
    src = tmp_path / "naif"
    src.mkdir()
    (src / "naif0012.tls").write_bytes(b"leap seconds " * 60000)
    (src / "pck00011.tpc").write_bytes(b"constants " * 1000)

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(src)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(cli, "KERNEL_URLS", {n: f"http://127.0.0.1:{s.server_port}/{n}" for n in ("naif0012.tls", "pck00011.tpc", "gone.bsp")})
    monkeypatch.setattr(cli, "SHA256", {n: hashlib.sha256((src / n).read_bytes()).hexdigest() for n in ("naif0012.tls", "pck00011.tpc")})
    yield src
    s.shutdown()


def test_download_checksum_and_progress(server, tmp_path):
    seen = []
    out = cli.fetch_kernels(["naif0012.tls", "pck00011.tpc"], tmp_path / "k", lambda n, d, t: seen.append((n, d, t)))
    assert [p.read_bytes() for p in out] == [(server / p.name).read_bytes() for p in out]
    assert len(seen) > 3 and all(0 < d <= t for _, d, t in seen)
    assert set(cli._known_hashes(tmp_path / "k")) == {"naif0012.tls", "pck00011.tpc"}


def test_nothing_is_left_after_a_failed_or_cancelled_download(server, tmp_path, monkeypatch):
    k = tmp_path / "k"
    assert cli.fetch_kernels(["naif0012.tls"], k, lambda *_: False) == []
    with pytest.raises(OSError):
        cli.fetch_kernels(["gone.bsp"], k)
    monkeypatch.setitem(cli.SHA256, "pck00011.tpc", "0" * 64)
    with pytest.raises(OSError, match="checksum"):
        cli.fetch_kernels(["pck00011.tpc"], k)
    assert list(k.iterdir()) == []


def test_the_files_in_use_have_the_expected_checksums():
    for name, digest in cli.SHA256.items():
        assert cli._sha256(spice.KERNEL_DIR / name) == digest, name


def test_first_launch_dialog_downloads_the_missing_files(server, tmp_path, monkeypatch, window):
    from PySide6 import QtWidgets
    k = tmp_path / "k"
    monkeypatch.setattr(spice, "KERNEL_DIR", k)
    monkeypatch.setitem(cli.KERNEL_URLS, "de440s.bsp", cli.KERNEL_URLS["pck00011.tpc"])
    monkeypatch.delitem(cli.SHA256, "de440s.bsp", raising=False)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **q: QtWidgets.QMessageBox.Yes)
    warned = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **q: warned.append(a[2]))
    window._check_spice_kernels_gui()
    assert not warned and {"naif0012.tls", "pck00011.tpc", "de440s.bsp"} <= {p.name for p in k.iterdir()}
