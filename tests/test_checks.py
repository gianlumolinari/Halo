"""Every published number shown under Checks, computed again."""
import pytest

from halo import checks


@pytest.mark.parametrize("key", list(checks.CHECKS))
def test_published_numbers(key):
    rows = checks.run(key)
    assert rows and all(r.tol is not None for r in rows)
    bad = [f"{r.quantity}: published {r.published}, Halo {r.halo:.6g}, allowed {r.tol}" for r in rows if not r.ok and not r.known]
    assert not bad, "\n".join(bad)
    assert not [r.quantity for r in rows if r.known and r.ok], "agrees now: the text and `known` are out of date"


def test_differences_larger_than_allowed_are_few_and_written_down():
    """`known` is for differences that the text names, not a way to pass."""
    import inspect
    source = inspect.getsource(checks)
    assert source.count("known=") == 1 and "the reason is not known" in checks.CHECKS["muralidharan_keeping"].what


def test_each_check_names_its_source_and_page():
    pytest.importorskip("PySide6")
    from halo.gui.registry import page_classes
    names = {c.__name__ for _g, cs in page_classes() for c in cs}
    for c in checks.CHECKS.values():
        assert c.page in names and len(c.source) > 40 and len(c.what) > 40
