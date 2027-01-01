"""Record a feature tour of the Halo desktop app as an MP4.

The script opens the real main window, drives the pages through their own
controls, and writes one frame per step to ffmpeg, so the movie shows what the
app draws (no mock-ups). Frames are captured one by one, not in real time, so a
slow computation never shows up as a frozen picture.

    python tools/record_showcase.py                       # docs/halo_tour.mp4, three windows at a time
    python tools/record_showcase.py --only moon_tours     # one scene
    python tools/record_showcase.py --stills /tmp/stills  # a few pictures per shot, no movie

Needs ffmpeg on the PATH and a display (the 3D views use OpenGL).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

W, H, FPS = 1920, 1200, 30
BAR = 86                                      # height of the caption below the window
ROOT = Path(__file__).resolve().parents[1]


class Recorder:
    def __init__(self, app, win, out: Path | None, stills: Path | None):
        self.app, self.win, self.stills = app, win, stills
        self.caption = ("", "")
        self.count = 0
        self.scene = ""
        self.ff = None
        if stills is not None:
            stills.mkdir(parents=True, exist_ok=True)
        else:
            self.ff = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                 "-r", str(FPS), "-i", "-", "-vf", "scale=1600:-2:flags=lanczos",
                 "-c:v", "libx264", "-preset", "slow", "-crf", "24",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                stdin=subprocess.PIPE)

    # ---- event loop helpers
    def pump(self, seconds=0.05):
        t0 = time.monotonic()
        while True:
            self.app.processEvents()
            if time.monotonic() - t0 >= seconds:
                return
            time.sleep(0.005)

    def wait(self, timeout=900.0):
        """Until the background job (and anything queued behind it) has drawn."""
        w = self.win
        self.pump(0.3)
        t0 = time.monotonic()
        while w.jobs.busy or w._cb or w.__dict__.get("_queue"):
            self.pump(0.05)
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("job did not finish")
        self.pump(0.4)

    # ---- frames
    def _decorate(self, img: QtGui.QImage, dialog=None) -> QtGui.QImage:
        """The window on top, the caption below it, and a dialog over the window if there is one."""
        out = QtGui.QImage(W, H, QtGui.QImage.Format_RGB888)
        out.fill(QtGui.QColor(9, 13, 22))
        p = QtGui.QPainter(out)
        p.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        top = QtCore.QRect(0, 0, W, H - BAR)
        p.drawImage(top, img)
        if dialog is not None:
            p.fillRect(top, QtGui.QColor(4, 7, 12, 150))
            d = dialog.grab().toImage()
            k = W / self.win.width()
            w, h = dialog.width() * k, dialog.height() * k
            f = min(1.0, (H - BAR - 60) / h, (W - 80) / w)
            box = QtCore.QRectF((W - w * f) / 2, (H - BAR - h * f) / 2, w * f, h * f)
            p.setPen(QtGui.QPen(QtGui.QColor(90, 110, 145), 2))
            p.drawRect(box)
            p.drawImage(box, d)
        title, sub = self.caption
        p.fillRect(QtCore.QRect(0, H - BAR, W, 2), QtGui.QColor(70, 130, 230))
        f = QtGui.QFont("Helvetica Neue", 21)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QtGui.QColor(240, 244, 250))
        p.drawText(QtCore.QRect(36, H - 80, W - 72, 40), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, title)
        p.setFont(QtGui.QFont("Helvetica Neue", 15))
        p.setPen(QtGui.QColor(160, 178, 205))
        p.drawText(QtCore.QRect(36, H - 42, W - 72, 32), QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, sub)
        p.end()
        return out

    def _emit(self, img: QtGui.QImage, tag=""):
        if self.stills is not None:
            img.save(str(self.stills / f"{self.scene}_{self.count:04d}{tag}.jpg"), "JPG", 85)
        else:
            if img.bytesPerLine() == W * 3:
                self.ff.stdin.write(bytes(img.constBits())[: W * H * 3])
            else:
                bits = bytes(img.constBits())
                bpl = img.bytesPerLine()
                self.ff.stdin.write(b"".join(bits[r * bpl: r * bpl + W * 3] for r in range(H)))
        self.count += 1

    def shot(self, n, step=None, title=None, sub=None, dialog=None):
        """n frames of the window; step(i, n) runs before each one. Without a step one picture is enough."""
        if title is not None:
            self.caption = (title, sub or "")
        idx = range(n) if self.stills is None else sorted({0, n // 2, n - 1})
        for i in idx:
            if step is not None:
                step(i, n)
            self.pump(0.02)
            if self.stills is not None and i != idx[-1] and i != 0:
                continue
            if step is not None or i == idx[0]:
                img = self._decorate(self.win.grab().toImage(), dialog)
            self._emit(img)

    def card(self, lines, seconds=3.0):
        img = QtGui.QImage(W, H, QtGui.QImage.Format_RGB888)
        img.fill(QtGui.QColor(9, 13, 22))
        p = QtGui.QPainter(img)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        y = H // 2 - 40 * len(lines) + 90
        QtGui.QIcon(str(ROOT / "src/halo/gui/icon.svg")).paint(p, QtCore.QRect(W // 2 - 150, y - 310, 300, 300))
        for k, text in enumerate(lines):
            f = QtGui.QFont("Helvetica Neue", 64 if k == 0 else 24)
            f.setBold(k == 0)
            p.setFont(f)
            p.setPen(QtGui.QColor(240, 244, 250) if k == 0 else QtGui.QColor(160, 178, 205))
            h = 110 if k == 0 else 48
            p.drawText(QtCore.QRect(0, y, W, h), QtCore.Qt.AlignCenter, text)
            y += h
        p.end()
        for _ in range(int(seconds * FPS) if self.stills is None else 1):
            self._emit(img)

    def close(self):
        if self.ff is not None:
            self.ff.stdin.close()
            self.ff.wait()


# ---- small helpers used by the scenes
def spin(scene, deg=0.5):
    return lambda i, n: scene.orbit(deg, 0)


def sweep(slider, setter=None, lo=0.0, hi=1.0):
    """Move a slider from lo to hi (fractions of its range) over the shot."""
    def step(i, n):
        a, b = slider.minimum(), slider.maximum()
        v = int(round(a + (b - a) * (lo + (hi - lo) * i / max(n - 1, 1))))
        slider.setValue(v)
        if setter is not None:
            setter(v)
    return step


def tab(page, name):
    if not page.tabs.show_name(name):
        raise KeyError(name)


# ---- scenes, in the order of the movie
def sc_atlas(r, w):
    w.show_page(w.page["WelcomePage"])
    r.pump(0.8)
    r.shot(60, None, "Start", "Choose a body of the Solar System, open a page, or follow an exercise")
    p = w.page["SolarSystemAtlasPage"]
    w.show_page(p)
    r.pump(1.0)
    p._spin_timer.stop()
    for key, text in (("saturn", "Saturn"), ("europa", "Europa"), ("67p", "Comet 67P/Churyumov–Gerasimenko, shape measured by Rosetta"),
                      ("bennu", "Bennu, shape measured by OSIRIS-REx"), ("mars", "Mars: “Design a mission to this body”")):
        p.select_body(key)
        r.pump(0.6)
        r.shot(54, lambda i, n: (p._step_spin(), p._step_spin()), "Solar System atlas: planets, moons, asteroids and comets", text)


def sc_missions(r, w):
    p = w.page["MissionsPage"]
    w.show_page(p)
    r.pump(1.0)
    p.timer.stop()
    turn = spin(p.scene, 0.8)
    for key, text in (("voyager2", "Voyager 2: Jupiter, Saturn, Uranus and Neptune"), ("cassini", "Cassini–Huygens: two flybys of Venus, the Earth and Jupiter"),
                      ("rosetta", "Rosetta: on the way to comet 67P"), ("jwst", "James Webb Space Telescope: about the Sun–Earth point L2")):
        p.show_mission(key)
        r.pump(1.0)
        p.timer.stop()
        p.anim.stop()
        go = sweep(p.anim.slider)
        r.shot(80, lambda i, n: (go(i, n), turn(i, n)), "Missions: the trajectory and the spacecraft", text)


def sc_papers(r, w):
    p = w.page["PapersPage"]
    w.show_page(p)
    r.wait()
    for key, text in (("klmr", "Koon, Lo, Marsden and Ross (2000): the question, the background and the figure"),
                      ("campagnola", "Campagnola and Russell (2010): the equations, with the numbers they have in the paper")):
        p.show_paper(key)
        r.wait()
        sb = p.text.verticalScrollBar()
        r.shot(130, lambda i, n: sb.setValue(int(sb.maximum() * min(1.0, 0.9 * i / n))), "Reproduce a paper", text)
    r.shot(60, None, "Reproduce a paper", "The values printed in the paper next to the values computed by Halo")


def _mars(r, w):
    p = w.page["SolarSystemAtlasPage"]
    w.show_page(p)
    p.select_body("mars")
    p.open_in_designer()
    r.pump(0.3)
    w.run_primary()
    r.wait()
    return w.page["TransferPage"]


def sc_mission(r, w):
    p = _mars(r, w)
    tab(p, "Trajectory (3D)")
    r.shot(110, spin(p.scene, 0.45), "Interplanetary: Earth to Mars", "Launch and arrival dates found by a global search, with the JPL DE440 ephemeris")
    tab(p, "Animation")
    r.pump(0.5)
    p.anim.stop()
    r.shot(130, sweep(p.anim.slider), "Interplanetary: Earth to Mars", "The spacecraft and the planets")
    p.to_rockets()
    r.wait()
    q = w.page["LaunchVehiclePage"]
    q._spin_timer.stop()
    r.shot(100, lambda i, n: q._step_spin3d(), "Rockets: which one can launch it", "Published payload at the launch energy of this trajectory, with the source of each number")
    q.chk_lineup.setChecked(True)
    r.pump(0.6)
    r.shot(70, lambda i, n: q._step_spin3d(), "Rockets: side by side", "All at the same scale")
    q.chk_lineup.setChecked(False)
    from halo.gui.mission_card import MissionCard
    card = MissionCard(w, q)
    card.show()
    r.pump(0.6)
    r.shot(120, None, "Mission card", "Trajectory, mass budget and rocket on one page", dialog=card)
    card.close()


def sc_code(r, w):
    from halo.gui.code_export import show_code_export_dialog
    p = _mars(r, w)
    d = show_code_export_dialog(w, p)
    r.pump(0.6)
    r.shot(75, None, "Code: every result as a script", "Python, with numpy and scipy only: change a number and run it again", dialog=d)
    tabs = d.findChild(QtWidgets.QTabWidget)
    tabs.setCurrentIndex(1)
    r.pump(0.4)
    r.shot(75, None, "Code: every result as a script", "The same computation in MATLAB", dialog=d)
    tabs.setCurrentIndex(3)
    r.pump(0.4)
    r.shot(75, None, "Code: every result as a script", "The same flight as a script for NASA's GMAT", dialog=d)
    d.close()


def sc_moon_tours(r, w):
    a = w.page["SolarSystemAtlasPage"]
    w.show_page(a)
    a.select_body("europa")
    a.open_in_designer()
    r.pump(0.3)
    w.run_primary()
    r.wait()
    p = w.page["MoonToursPage"]
    tab(p, "Tisserand graph")
    r.shot(90, None, "Moon tours: flybys of Europa", "Each flyby moves the orbit along a line of constant excess speed on the Tisserand graph")
    tab(p, "3D")
    r.shot(90, spin(p.view3d, 0.5), "Moon tours: flybys of Europa", "The orbits about Jupiter between the flybys")


def sc_orbits(r, w):
    p = w.page["CR3BPPage"]
    w.show_page(p)
    p.point.setCurrentText("L2")
    p.kind.setCurrentText("halo-S")
    p.n.setValue(100)
    p.compute_family()
    r.wait()
    tab(p, "3D")
    r.shot(150, sweep(p.member, None, 0.02, 0.97), "Periodic orbits: the southern L2 halo family", "Coloured by the Jacobi constant; the orbit in gold moves through the family")
    p.member.setValue(int(p.member.maximum() * 0.3))
    p.compute_manifolds()
    r.wait()
    tab(p, "3D")
    r.shot(120, spin(p.scene, 0.5), "Invariant manifolds of a halo orbit", "Stable tubes in green, unstable tubes in red and orange")
    tab(p, "More families")
    q = p.special_tab
    for key in ("butterfly", "dragonfly"):
        q.show_family(key)
        r.pump(0.8)
        r.shot(80, spin(q.scene, 0.9), "Less common families: " + q.fam_cb.currentText().strip().lower(), q.result["note"].split(". ")[0].rstrip("."))


def sc_steps(r, w):
    p = w.page["CorrectionPage"]
    w.show_page(p)
    p.family.setCurrentIndex(1)
    p.suggest()
    r.wait()
    r.pump(0.6)
    r.shot(140, sweep(p.newton["slider"]), "Differential correction", "Newton's method closes a first guess into a halo orbit in a few iterations")
    q = w.page["FramesPage"]
    w.show_page(q)
    r.pump(0.8)
    r.shot(130, sweep(q.time), "Frames and rotations", "A direction cosine matrix, one rotation at a time, in symbols and in numbers")


def sc_connections(r, w):
    p = w.page["ConnectionsPage"]
    w.show_page(p)
    w.run_primary()
    r.wait()
    tab(p, "Section")
    r.shot(90, None, "Manifolds and connections: from L1 to L2", "Where the two manifolds cross on the Poincaré section, no manoeuvre is needed")
    tab(p, "3D")
    r.shot(120, spin(p.scene, 0.45), "Manifolds and connections: from L1 to L2", "The connection in gold")


def sc_cyclers(r, w):
    q = w.page["CyclersPage"]
    w.show_page(q)
    r.pump(0.6)
    q.preset_cb.setCurrentIndex(1)
    q.load_ross_preset()
    r.wait()
    tab(q, "Animation")
    r.pump(0.8)
    q.player.stop()
    r.shot(150, sweep(q.player.slider), "Cyclers", "A stable Earth–Moon cycler of Ross and Roberts-Tsoukkas (AAS 25-621), in the rotating and the inertial frame")


def sc_fidelity(r, w):
    p = w.page["ModelFidelityPage"]
    w.show_page(p)
    w.run_primary()
    r.wait()
    tab(p, "Top view")
    r.shot(100, None, "Model fidelity", "The same initial state in the three-body problem, with the Moon's eccentricity, with the Sun, and with DE440")


def sc_learn(r, w):
    from halo.gui.exercises import open_exercise
    from halo.gui.vary import open_vary
    p = w.page["MoonToursPage"]
    w.show_page(p)
    w.run_primary()
    r.wait()
    d = open_vary(w, p)
    r.wait()
    r.pump(0.5)
    r.shot(90, None, "Vary", "One input over a range, and what it does to the result", dialog=d)
    d.close()
    e = open_exercise(w, "nrho")
    r.wait()
    e.hint()
    e.answer()
    r.wait()
    r.pump(0.5)
    r.shot(120, None, "Exercises", "A question, a hint, the answer worked out on the page, and the code for it", dialog=e)
    e.close()


SCENES = [("atlas", sc_atlas), ("missions", sc_missions), ("mission", sc_mission), ("code", sc_code), ("moon_tours", sc_moon_tours), ("orbits", sc_orbits),
          ("steps", sc_steps), ("connections", sc_connections), ("cyclers", sc_cyclers), ("fidelity", sc_fidelity),
          ("papers", sc_papers), ("learn", sc_learn)]


def record(names, out, stills, cards):
    """Record the scenes into one file; True when all of them worked."""
    from halo.gui import app as A
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("Halo")
    A.dark_palette(app)
    w = A.MainWindow()
    w.closeEvent = lambda e: e.accept()          # the recording never saves window state or asks to save
    w.show()
    r = Recorder(app, w, out, stills)
    r.pump(1.0)
    w.resize(1600, round(1600 * (H - BAR) / W))
    r.pump(0.5)
    failed = []
    if "first" in cards:
        r.card(["Halo", "Trajectory design and three-body dynamics"], 2.5)
    for name, fn in SCENES:
        if name not in names:
            continue
        r.scene = name
        t0 = time.monotonic()
        try:
            fn(r, w)
        except Exception:  # noqa: BLE001  (one scene failing must not lose the others)
            failed.append(name)
            traceback.print_exc()
        print(f"{name}: {time.monotonic() - t0:.0f} s, {r.count} frames so far", flush=True)
    if "last" in cards:
        r.card(["Halo", "macOS, Windows and Linux  ·  BSD licence", "github.com/gianlumolinari/Halo"], 3.0)
    r.close()
    w.jobs.shutdown() if hasattr(w.jobs, "shutdown") else None
    print("failed scenes:", failed or "none", flush=True)
    return not failed


def main():
    names = [n for n, _ in SCENES]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "halo_tour.mp4")
    ap.add_argument("--only", nargs="*", choices=names, metavar="SCENE", help="scenes: " + ", ".join(names))
    ap.add_argument("--stills", type=Path, help="write a few JPGs per shot to this folder instead of a movie")
    ap.add_argument("--windows", type=int, default=3, help="windows recording at the same time")
    ap.add_argument("--cards", nargs="*", default=[], help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.only:
        return 0 if record(a.only, a.out, a.stills, a.cards) else 1
    # each scene in a process of its own, a few at a time, then joined without encoding again
    with tempfile.TemporaryDirectory() as td:
        def one(k):
            part = Path(td) / f"{k:02d}.mp4"
            cards = (["first"] if k == 0 else []) + (["last"] if k == len(names) - 1 else [])
            cmd = [sys.executable, __file__, "--only", names[k], "--out", str(part), "--cards", *cards]
            return subprocess.run(cmd + (["--stills", str(a.stills)] if a.stills else [])).returncode
        with ThreadPoolExecutor(a.windows) as pool:
            codes = list(pool.map(one, range(len(names))))
        if any(codes):
            print("failed:", [n for n, c in zip(names, codes) if c])
            return 1
        if a.stills:
            return 0
        lst = Path(td) / "list.txt"
        lst.write_text("".join(f"file '{Path(td) / f'{k:02d}.mp4'}'\n" for k in range(len(names))))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        "-movflags", "+faststart", str(a.out)], check=True)
    print(f"{a.out}: {a.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    sys.exit(main())
