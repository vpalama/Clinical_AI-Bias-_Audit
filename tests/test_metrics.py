"""Metric correctness on small hand-checkable data, cross-checked with scikit-learn."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from modules.metrics import compute_metrics, normalize_threshold, predict_positive

# 5 positives, 5 negatives. At threshold 0.5: TP=4 FN=1 FP=2 TN=3
Y = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
S = [0.9, 0.8, 0.7, 0.5, 0.2, 0.6, 0.55, 0.2, 0.1, 0.05]


def test_hand_checked_values():
    m = compute_metrics(Y, S, 0.5)
    assert (m.tp, m.fn, m.fp, m.tn) == (4, 1, 2, 3)
    assert m.n == 10 and m.positives == 5 and m.negatives == 5
    assert m.accuracy == pytest.approx(0.7)
    assert m.sensitivity == pytest.approx(0.8)
    assert m.specificity == pytest.approx(0.6)
    assert m.fpr == pytest.approx(0.4)
    assert m.fnr == pytest.approx(0.2)
    assert m.selection_rate == pytest.approx(0.6)
    assert m.precision == pytest.approx(4 / 6)
    assert m.f1 == pytest.approx(8 / 11)


def test_matches_scikit_learn():
    pred = (np.array(S) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(Y, pred).ravel()
    m = compute_metrics(Y, S, 0.5)
    assert (m.tp, m.fp, m.tn, m.fn) == (tp, fp, tn, fn)
    assert m.sensitivity == pytest.approx(recall_score(Y, pred))
    assert m.precision == pytest.approx(precision_score(Y, pred))
    assert m.f1 == pytest.approx(f1_score(Y, pred))


def test_threshold_equality_is_positive():
    assert predict_positive([0.5], 0.5).tolist() == [True]
    assert predict_positive([0.49999], 0.5).tolist() == [False]
    assert compute_metrics([1], [0.5], 0.5).tp == 1


def test_threshold_float_noise_is_neutralised():
    assert normalize_threshold(0.1 + 0.2) == 0.3
    assert predict_positive([0.3], 0.1 + 0.2).tolist() == [True]


def test_zero_positives_not_estimable():
    m = compute_metrics([0, 0, 0], [0.9, 0.1, 0.2], 0.5)
    assert m.sensitivity is None and m.fnr is None
    assert "positive" in m.reasons["sensitivity"] and "fnr" in m.reasons
    assert m.specificity == pytest.approx(2 / 3)  # other metrics still computed


def test_zero_negatives_not_estimable():
    m = compute_metrics([1, 1], [0.9, 0.1], 0.5)
    assert m.specificity is None and m.fpr is None
    assert m.sensitivity == pytest.approx(0.5)


def test_no_predicted_positives_gives_precision_not_estimable():
    m = compute_metrics([1, 0], [0.1, 0.2], 0.5)
    assert m.precision is None and m.selection_rate == 0.0  # zero is a real value here


def test_empty_input_all_not_estimable():
    m = compute_metrics([], [], 0.5)
    assert m.n == 0
    for name in ("accuracy", "sensitivity", "specificity", "fpr", "fnr", "selection_rate", "precision", "f1"):
        assert getattr(m, name) is None


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_metrics([1, 0], [0.5], 0.5)
