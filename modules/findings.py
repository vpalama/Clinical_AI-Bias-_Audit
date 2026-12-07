"""Short, dynamic interpretation generated from a completed audit."""
from __future__ import annotations

import config
from modules.fairness import FairnessResult
from modules.formatting import fmt_int, fmt_pct, fmt_pp, fmt_threshold
from modules.metrics import Metrics


def small_group_flags(groups: list) -> list[str]:
    """Display-only cautions for small groups (never changes a calculation)."""
    out = []
    for g in groups:
        m: Metrics = g.metrics
        if m.n == 0:
            continue
        problems = []
        if m.n < config.MIN_GROUP_N:
            problems.append(f"only {m.n} records")
        if m.n and m.positives < config.MIN_CLASS_N:
            problems.append(f"only {m.positives} actual positives")
        if m.n and m.negatives < config.MIN_CLASS_N:
            problems.append(f"only {m.negatives} actual negatives")
        if problems:
            out.append(f"{g.display_name}: {', '.join(problems)}; estimates may be unstable.")
    return out


def _miss_text(overall: Metrics) -> str:
    if overall.fnr is None:
        return "The share of actual positives missed is not estimable."
    return f"Approximately {fmt_pct(overall.fnr)} of actual positive cases were missed."


def build_findings(
    *, comparison_label: str, threshold: float, n_loaded: int, n_eligible: int,
    n_excluded: int, reason_counts: dict[str, int], overall: Metrics,
    groups: list, fairness: FairnessResult,
) -> list[str]:
    """Return three dynamically generated findings sections."""
    summary = (
        f"{fmt_int(n_loaded)} records, {comparison_label}, threshold "
        f"{fmt_threshold(threshold)} (positive when score \u2265 threshold); "
        f"{fmt_int(n_eligible)} eligible, {fmt_int(n_excluded)} excluded."
    )
    performance = (
        f"Accuracy {fmt_pct(overall.accuracy)}, sensitivity "
        f"{fmt_pct(overall.sensitivity)}, and specificity {fmt_pct(overall.specificity)}. "
        f"{_miss_text(overall)}"
    )

    parts = []
    for gap, label in (
        (fairness.equal_opportunity, "sensitivity"),
        (fairness.fpr_gap, "false-positive rate"),
    ):
        if gap.value is None:
            parts.append(f"{label.capitalize()} gap: {fmt_pp(None)}.")
        else:
            parts.append(
                f"{label.capitalize()}: {gap.high_group} {fmt_pct(gap.high_value)} versus "
                f"{gap.low_group} {fmt_pct(gap.low_value)} ({fmt_pp(gap.value)} gap)."
            )
    key_differences = " ".join(parts)
    if any(g.value is None for g in (fairness.equal_opportunity, fairness.fpr_gap, fairness.demographic_parity)):
        key_differences += " Each gap requires at least two groups with estimable values."
    prevalence = [g for g in groups if g.metrics.n > 0]
    rates = [g.metrics.positives / g.metrics.n for g in prevalence]
    if len(rates) > 1 and max(rates) - min(rates) >= 0.05:
        prevalences = ", ".join(
            f"{g.display_name} {fmt_pct(g.metrics.positives / g.metrics.n)}"
            for g in prevalence
        )
        key_differences += f" Actual-positive prevalence also differs ({prevalences})."
    if fairness.demographic_parity.value is not None:
        key_differences += f" Demographic parity gap: {fmt_pp(fairness.demographic_parity.value)}."

    return [
        f"Audit Summary\n{summary}",
        f"Overall Model Performance\n{performance}",
        f"Key Group Differences\n{key_differences}",
    ]
