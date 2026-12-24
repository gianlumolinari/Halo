"""Small helpers for Page.problems(): each returns a list of messages."""
from __future__ import annotations


def date_order(d0, d1, what):
    return [f"{what}: the start must be before the end"] if d0.date() >= d1.date() else []


def range_rows(table, c_lo, c_hi, what):
    """Rows of a QTableWidget whose columns c_lo, c_hi hold a numeric range."""
    out = []
    for r in range(table.rowCount()):
        a, b = table.item(r, c_lo), table.item(r, c_hi)
        try:
            lo, hi = float(a.text()), float(b.text())
        except (AttributeError, ValueError):
            out.append(f"{what}, row {r + 1}: enter two numbers")
            continue
        if not 0 < lo < hi:
            out.append(f"{what}, row {r + 1}: need 0 < min < max (now {lo:g}, {hi:g})")
    return out


def parse_ranges(text, n, what):
    """'150-700' or '150-700, 200-900' (one range, or one per leg)."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) not in (1, n):
        return [f"{what}: give one range, e.g. 150-700" if n == 1 else
                f"{what}: give one range or {n} (one per leg), e.g. 150-700, 200-900"]
    out = []
    for k, p in enumerate(parts):
        try:
            lo, hi = (float(v) for v in p.split("-"))
        except ValueError:
            out.append(f"{what} '{p}': write it as min-max in days")
            continue
        if not 0 < lo < hi:
            out.append(f"{what} '{p}': need 0 < min < max")
    return out
