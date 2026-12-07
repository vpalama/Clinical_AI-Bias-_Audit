"""Fairness gap tests."""
from __future__ import annotations

import pytest

from modules.fairness import compute_fairness
from modules.metrics import Metrics


def M(sens, fpr, sel, n=100, reasons=None):
    return Metrics(n=n, positives=50, negatives=50, tp=0, fp=0, tn=0, fn=0, predicted_positive=0,
                   accuracy=0.5, sensitivity=sens, specificity=None if fpr is None else 1 - fpr,
                   fpr=fpr, fnr=None if sens is None else 1 - sens, selection_rate=sel,
                   precision=None, f1=None, reasons=reasons or {})


def test_gaps_two_groups():
    r = compute_fairness({"A": M(0.85, 0.10, 0.475), "B": M(0.75, 0.30, 0.425)})
    assert r.demographic_parity.value == pytest.approx(0.05)
    assert r.equal_opportunity.value == pytest.approx(0.10)  # 85% - 75% = 10 pp
    assert r.fpr_gap.value == pytest.approx(0.20)
    assert r.equalized_odds.value == pytest.approx(0.20)  # larger of 0.10 and 0.20
    assert r.equalized_odds_driver == "false-positive-rate gap"
    assert (r.equal_opportunity.high_group, r.equal_opportunity.low_group) == ("A", "B")


def test_equalized_odds_driven_by_sensitivity_and_tie():
    r = compute_fairness({"A": M(0.9, 0.1, 0.5), "B": M(0.6, 0.2, 0.5)})
    assert r.equalized_odds.value == pytest.approx(0.30) and r.equalized_odds_driver == "sensitivity gap"
    r = compute_fairness({"A": M(0.8, 0.1, 0.5), "B": M(0.6, 0.3, 0.5)})
    assert r.equalized_odds_driver == "tie"


def test_three_groups_use_max_minus_min():
    r = compute_fairness({"A": M(0.9, 0.1, 0.5), "B": M(0.5, 0.1, 0.4), "C": M(0.7, 0.1, 0.2)})
    assert r.equal_opportunity.value == pytest.approx(0.4)
    assert r.demographic_parity.value == pytest.approx(0.3)


def test_equal_values_use_distinct_groups_for_high_and_low():
    r = compute_fairness({"Female": M(0.7, 0.15, 0.425), "Male": M(0.7, 0.15, 0.425)})
    for gap in (r.demographic_parity, r.equal_opportunity, r.fpr_gap):
        assert gap.value == pytest.approx(0.0)
        assert gap.high_group == "Female" and gap.low_group == "Male"


def test_missing_metric_makes_gap_not_estimable_not_zero():
    reasons = {"sensitivity": "No actual positive cases in this group (TP + FN = 0)."}
    r = compute_fairness({"A": M(0.8, 0.1, 0.5), "B": M(None, 0.3, 0.4, reasons=reasons)})
    assert r.equal_opportunity.value is None
    assert "B" in r.equal_opportunity.reason and "positive" in r.equal_opportunity.reason
    assert r.equalized_odds.value is None  # needs both components
    assert r.demographic_parity.value == pytest.approx(0.1)  # unaffected metric still estimable
    assert r.fpr_gap.value == pytest.approx(0.2)


def test_gap_is_not_calculated_from_partial_set_when_another_group_is_unestimable():
    reasons = {"sensitivity": "No actual positive cases in this group (TP + FN = 0)."}
    r = compute_fairness({
        "A": M(0.8, 0.1, 0.5),
        "B": M(0.4, 0.3, 0.4),
        "C": M(None, 0.2, 0.3, reasons=reasons),
    })
    assert r.equal_opportunity.value is None
    assert r.equal_opportunity.included_groups == ()
    assert "C" in r.equal_opportunity.reason
    assert "every comparison group" in r.equal_opportunity.reason
    assert r.fpr_gap.value == pytest.approx(0.2)
    assert r.equalized_odds.value is None


def test_empty_group_makes_gap_not_estimable():
    r = compute_fairness({
        "A": M(0.8, 0.1, 0.5),
        "B": M(0.4, 0.3, 0.4),
        "C": M(None, None, None, n=0),
    })
    assert r.demographic_parity.value is None
    assert r.equal_opportunity.value is None
    assert r.fpr_gap.value is None
    assert "C" in r.demographic_parity.reason


def test_single_group_cannot_produce_gap():
    r = compute_fairness({"A": M(0.8, 0.1, 0.5)})
    for gap in (r.demographic_parity, r.equal_opportunity, r.fpr_gap, r.equalized_odds):
        assert gap.value is None and gap.reason
    assert compute_fairness({}).equal_opportunity.value is None
