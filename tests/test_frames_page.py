"""The page Frames and rotations: the numbers written in the derivations, and the frames on a date."""
import math
import re

import numpy as np
import pytest

pytest.importorskip("PySide6")

from halo import rotations as R  # noqa: E402
from halo import spice, synodic  # noqa: E402

STATE = [1.12, 0.03, -0.05, 0.01, 0.17, 0.02]


# ---- the arithmetic on the page, done again
def _python(side):
    """One side of an equation as a Python expression, or None if there is a symbol in it."""
    s = re.sub(r"\\ *\\mathrm\{[^{}]*\}|\\ |\\,|\^\\circ|&", "", side)
    s = re.sub(r"\\mathrm\{(?:km|s|km/s|km/s\^2|LU|LU/TU)\}", "", s)
    s = s.replace(r"\cdot", "*").replace("^2", "**2")
    s = re.sub(r"\\times10\^\{(-?\d+)\}", r"*10.0**(\1)", s)
    for _ in range(3):
        s = re.sub(r"\\d?frac\{([^{}\\]*)\}\{([^{}\\]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\{([^{}\\]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"(\d)\(", r"\1*(", s.strip().rstrip(",").strip())
    return s if re.search(r"\d", s) and re.fullmatch(r"(?:sqrt|[-+*/().\d\s])+", s) else None


NUMBER = re.compile(r"(?<![\d.])\d+\.\d+(?!\d|\*\*\()")                # a rounded number, not the 10.0 of a power of ten


def _value(s):
    """The value and how far off it may be, because every number on the page is rounded."""
    f = lambda q: eval(q, {"__builtins__": {}}, {"sqrt": math.sqrt})  # noqa: E731, S307 (digits and operators only)
    v, err = f(s), 0.0
    for m in NUMBER.finditer(s):
        half = 0.5 * 10.0 ** -(len(m.group()) - m.group().index(".") - 1)
        err += abs(f(s[:m.start()] + f"({m.group()}+{half!r})" + s[m.end():]) - v)
    return v, err


def _rows(source):
    from halo.gui import tex
    for display, inline in tex._MATH.findall(source):
        body = display or inline
        for m in re.finditer(r"\\begin\{aligned\}(.*?)\\end\{aligned\}", body, re.S):
            yield from re.split(r"\\\\", m.group(1))
        if "\\begin" not in body:
            yield body


def _check_arithmetic(source):
    from halo.gui import tex
    n = 0
    for row in _rows(source):
        for part in re.split(r"\\qquad|\\quad|\\Rightarrow", row):
            sides = [_python(s) for s in tex._sides(part)]
            for a, b in zip(sides, sides[1:]):
                if a and b:
                    (x, ex), (y, ey) = _value(a), _value(b)
                    assert abs(x - y) <= 1.01 * (ex + ey) + 1e-12 * abs(x), (row, x, y, ex + ey)
                    n += 1
    return n


@pytest.mark.parametrize("case", R.CASES, ids=lambda c: c.key)
def test_every_sum_in_a_derivation_is_right(case):
    from halo.gui.frames_text import inverse_html, lesson_html
    rng = np.random.default_rng(3)
    for k in range(3):
        s = R.Sequence.of(("321", "313", "212")[k], "αβγ") if case.key == "euler" else R.Sequence(case.turns)
        a = np.radians(case.angles) if k == 0 else np.radians([rng.uniform(*q) for q in case.ranges])
        scale = 1.0 if k == 0 else -1.7
        v = np.array(case.velocity or (0.0, 0.0, 0.0))
        assert _check_arithmetic(lesson_html(case, s, a, scale * np.array(case.vector), scale * v, "dark")) >= (8 if len(s.turns) == 1 else 15)
        _check_arithmetic(inverse_html(s.matrix(a), "dark"))


@pytest.mark.parametrize("old", synodic.FRAMES)
def test_every_sum_on_a_date_is_right(old):
    from halo.gui.frames_text import date_html
    for utc in ("2028-03-01", "2033-11-17"):
        et = spice.utc2et(utc)
        for new in synodic.FRAMES:
            c = synodic.conversion(synodic.convert(STATE, et, "EM", old), et, old, new)
            n = _check_arithmetic(date_html(c, utc, "dark"))
            assert n >= (0 if old == new else 6 if not (c.old.synodic or c.new.synodic) and old.split("/")[1] != new.split("/")[1] else 1)


def test_the_check_finds_a_wrong_sum():
    assert _check_arithmetic(r"$$a=0.50\cdot2.00+0.25\cdot(-4.00)=0.00$$") == 1
    with pytest.raises(AssertionError):
        _check_arithmetic(r"$$a=0.50\cdot2.00-0.25\cdot(-4.00)=0.00$$")


# ---- the page
@pytest.fixture
def page(window):
    p = window.page["FramesPage"]
    window.show_page(p)
    p.which.setCurrentIndex(p.which.findData("date"))
    yield p
    p.old.setCurrentIndex(p.old.findData("EM"))
    p.new.setCurrentIndex(p.new.findData("SE"))
    p.which.setCurrentIndex(0)


def test_frames_on_a_date(page):
    """From and To: the spacecraft stays where it is when the first frame changes, and Swap goes back to the same numbers."""
    p, et = page, spice.utc2et("2028-03-01")
    assert np.allclose(p.state(), STATE) and np.allclose(p.conversion().result, synodic.convert(STATE, et, "EM", "SE"))
    for _ in range(3):
        p.swap.click()
        p.swap.click()
    assert p.old.currentData() == "EM" and np.abs(p.state() - STATE).max() < 1e-11
    p.old.setCurrentIndex(p.old.findData("J2000/SUN"))
    assert np.allclose(p.state(), synodic.convert(STATE, et, "EM", "J2000/SUN"), rtol=1e-12)
    assert "[km]" in p.vec_box.title() and p.vec[0].decimals() == 6
    p.old.setCurrentIndex(p.old.findData("EM"))
    assert np.abs(p.state() - STATE).max() < 1e-9 and "[LU]" in p.vec_box.title()
    p.vec[0].setValue(1.15)                                            # typed numbers count, not the ones kept from before
    assert p.state()[0] == 1.15 and p.conversion().state[0] == 1.15


def test_picture_turns_end_at_the_new_axes(page):
    p = page
    for old in synodic.FRAMES:
        p.old.setCurrentIndex(p.old.findData(old))
        for new in synodic.FRAMES:
            p.new.setCurrentIndex(p.new.findData(new))
            assert np.abs(p.matrix() - p.conversion().C).max() < 1e-7
            assert p.time.maximum() == 100 * len(p.sequence().turns) and p.text.source()


def test_every_case_draws_and_the_inputs_fit_it(window):
    p = window.page["FramesPage"]
    window.show_page(p)
    try:
        for i in range(p.which.count()):
            p.which.setCurrentIndex(i)
            key = p.which.currentData()
            assert p.rows.isRowVisible(p.old) == (key == "date") and p.rows.isRowVisible(p.order) == (key == "euler")
            assert p.angle_box.isHidden() == (key == "date")
            for t in (0, p.time.maximum() // 2, p.time.maximum()):
                p.time.setValue(t)
            assert "Sources" in p.text.source()
    finally:
        p.which.setCurrentIndex(0)


# ---- long equations in a narrow column
def _numbers_and_letters(tex):
    return re.sub(r"\\begin\{aligned\}|\\end\{aligned\}|\\q?quad|\\\\|&|\s", "", tex)


def test_long_equations_are_broken_without_losing_anything():
    """Narrow columns: the same symbols in the same order on more lines, large enough to read, no line that ends in an arrow or a name."""
    from halo.gui import tex
    from halo.gui.frames_text import date_html, lesson_html
    et = spice.utc2et("2028-03-01")
    pages = [date_html(synodic.conversion(synodic.convert(STATE, et, "EM", a), et, a, b), "2028-03-01", "dark")
             for a, b in (("EM", "SE"), ("ECLIPJ2000/EARTH", "EM"), ("SE*", "J2000/EARTH"))]
    for case in R.CASES:
        s = R.Sequence.of("321", "αβγ") if case.key == "euler" else R.Sequence(case.turns)
        pages.append(lesson_html(case, s, np.radians(case.angles), np.array(case.vector), np.array(case.velocity or (0, 0, 0)), "dark"))
    more = 0
    for page in pages:
        for display, _ in tex._MATH.findall(page):
            if display:
                new = tex.broken(display, tex.SIZE, 320.0)
                assert _numbers_and_letters(new) == _numbers_and_letters(display)
                assert tex.layout(new, tex.SIZE).width <= 320.0 / 0.5
                if new != display:
                    more += 1
                    for row in tex._cut(tex._WHOLE.fullmatch(new).group(1), "\\\\"):
                        name, rest = tex._cut(row, "&")
                        assert rest.startswith(("=", tex._INDENT)) and not rest.rstrip().endswith("Rightarrow"), row
                assert tex.broken(display, tex.SIZE, 5000.0) == display
    assert more > 60


def test_a_comma_stays_with_its_formula():
    from halo.gui import tex
    seen = []
    html = tex.typeset("The angle $a=2$, and $b$. A price in $$c=3$$ text.", lambda *a: seen.append(a[0]) or "0", 400.0)
    assert seen == ["a=2{,}", "b{.}", "c=3"] and "> and" in html
