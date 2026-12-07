"""Demographic parity, equal opportunity and equalized odds gaps.

Gaps are fractions (0.10 = 10 percentage points). If any group's required metric
is not estimable the whole gap is not estimable: groups are never skipped and
missing values are never replaced by zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from modules.metrics import METRIC_LABELS, Metrics

MIN_GROUPS_REASON = "At least two comparison groups are required for a between-group gap."


@dataclass(frozen=True)
class GapResult:
    """One between-group gap. value is None when not estimable (see reason)."""

    name: str
    metric: str  # Metrics attribute the gap is based on
    value: float | None
    reason: str | None = None
    high_group: str | None = None
    high_value: float | None = None
    low_group: str | None = None
    low_value: float | None = None
    included_groups: tuple[str, ...] = ()


@dataclass(frozen=True)
class FairnessResult:
    """All gaps for one audit."""

    n_groups: int
    demographic_parity: GapResult
    equal_opportunity: GapResult
    fpr_gap: GapResult
    equalized_odds: GapResult
    equalized_odds_driver: str | None  # which component set the equalized odds gap


def compute_gap(name: str, metric: str, groups: dict[str, Metrics]) -> GapResult:
    """Compare values only when the metric is estimable for every group."""
    label = METRIC_LABELS[metric]
    values = {g: getattr(m, metric) for g, m in groups.items() if m.n > 0 and getattr(m, metric) is not None}
    unavailable = [
        f"{g} ({m.reasons.get(metric, 'no eligible records' if m.n == 0 else 'metric not estimable').rstrip('.')})"
        for g, m in groups.items() if m.n == 0 or getattr(m, metric) is None
    ]
    if len(groups) < 2:
        detail = f" Not estimable for: {'; '.join(unavailable)}." if unavailable else ""
        return GapResult(name, metric, None, MIN_GROUPS_REASON + detail)
    if unavailable:
        reason = (
            f"The {label.lower()} gap requires an estimable rate for every comparison group. "
            f"Not estimable for: {'; '.join(unavailable)}."
        )
        return GapResult(name, metric, None, reason)
    high_value = max(values.values())
    low_value = min(values.values())
    # For a tied result, show distinct groups when possible. This avoids
    # implying that one group is both higher and lower than itself.
    high = next(g for g in values if values[g] == high_value)
    low = next((g for g in values if values[g] == low_value and g != high), high)
    return GapResult(
        name, metric, high_value - low_value,
        high_group=high, high_value=high_value, low_group=low, low_value=low_value,
        included_groups=tuple(values),
    )


def compute_fairness(groups: dict[str, Metrics]) -> FairnessResult:
    """Compute the three requested gaps (plus the false-positive-rate component)."""
    dp = compute_gap("Demographic parity gap", "selection_rate", groups)
    eo = compute_gap("Equal opportunity gap", "sensitivity", groups)
    fpr = compute_gap("False-positive-rate gap", "fpr", groups)

    if eo.value is not None and fpr.value is not None:
        value = max(eo.value, fpr.value)
        if math.isclose(eo.value, fpr.value, rel_tol=0.0, abs_tol=1e-9):
            driver = "tie"
        else:
            driver = "sensitivity gap" if eo.value > fpr.value else "false-positive-rate gap"
        eodds = GapResult("Equalized odds gap", "equalized_odds", value)
    else:
        parts = [g.reason for g in (eo, fpr) if g.value is None and g.reason]
        reason = "Requires both the sensitivity gap and the false-positive-rate gap. " + " ".join(parts)
        eodds = GapResult("Equalized odds gap", "equalized_odds", None, reason)
        driver = None

    return FairnessResult(len(groups), dp, eo, fpr, eodds, driver)
