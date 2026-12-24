"""Models from ESA's SciFleet: download and conversion, with a small object in place of ESA's."""
import io
import zipfile

import numpy as np
import pytest

from halo import cli
from halo import esa_models as E

OBJ = """o Body
v 0 0 0
v 2 0 0
v 2 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
usemtl m
f 1/1/1 2/2/1 3/3/1 4/4/1
"""


def _png():
    from PIL import Image
    f = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), (200, 40, 40), np.uint8)).save(f, "PNG")
    return f.getvalue()


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Files by address, given in place of the network."""
    monkeypatch.setattr(E, "MODEL_DIR", tmp_path / "models")
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("textures/juice_BaseColor.png", _png())
    files, asked = {"juice.obj": OBJ.encode(), "juice_textures.zip": z.getvalue()}, []

    class Reply(io.BytesIO):
        cut = 0

        def __init__(self, b):
            super().__init__(b[: len(b) - Reply.cut])
            self.headers = {"Content-Length": str(len(b))}

    def urlopen(req, timeout=None):
        asked.append(req)
        return Reply(files[req.full_url.rsplit("/", 1)[1]])
    monkeypatch.setattr(E.urllib.request, "urlopen", urlopen)
    return Reply, asked


def test_fetch_converts_and_asks_only_for_the_two_files(server):
    out = E.fetch("juice")
    assert out == E.path("juice") and out.is_file()
    assert [q.full_url for q in server[1]] == [f"{E.BASE}/juice/juice.obj", f"{E.BASE}/juice/juice_textures.zip"]
    assert server[1][0].get_header("User-agent") == "halo"                      # nothing about the user
    d = np.load(out, allow_pickle=False)
    assert len(d.files) > 1


def test_a_broken_or_stopped_download_leaves_no_model(server):
    assert E.fetch("juice", progress=lambda *_: False) is None and not E.path("juice").is_file()
    server[0].cut = 5
    try:
        with pytest.raises(OSError, match="bytes received"):
            E.fetch("juice")
    finally:
        server[0].cut = 0
    assert not E.path("juice").is_file()


def test_command_line(server, capsys):
    assert cli.main(["models", "list"]) == 0 and "not downloaded" in capsys.readouterr().out
    assert cli.main(["models", "fetch", "juice"]) == 0
    assert cli.main(["models", "list"]) == 0 and "on this computer" in capsys.readouterr().out
    assert cli.main(["models", "fetch", "voyager"]) == 2
