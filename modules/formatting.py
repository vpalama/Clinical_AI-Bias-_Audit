"""Small display helpers shared by the UI and the PDF report."""
from __future__ import annotations

import math

import config


def is_none(value: object) -> bool:
    """True for None or NaN (the internal representation of 'not estimable')."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def fmt_pct(value: float | None, digits: int = 1) -> str:
    """Format a 0-1 fraction as a percentage; None becomes 'Not estimable'."""
    if is_none(value):
        return config.NOT_ESTIMABLE_TEXT
    return f"{value * 100:.{digits}f}%"


def fmt_pp(value: float | None, digits: int = 1) -> str:
    """Format a 0-1 gap as percentage points; None becomes 'Not estimable'."""
    if is_none(value):
        return config.NOT_ESTIMABLE_TEXT
    return f"{value * 100:.{digits}f} pp"


def fmt_int(value: int) -> str:
    """Thousands-separated integer."""
    return f"{int(value):,}"


def fmt_threshold(value: float) -> str:
    """Threshold with two decimals."""
    return f"{value:.{config.THRESHOLD_DECIMALS}f}"
