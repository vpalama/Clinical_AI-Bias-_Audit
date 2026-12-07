"""Confusion counts and rates. A zero denominator gives None ('Not estimable')."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

import config

NO_RECORDS = "No eligible records in this group."


@dataclass(frozen=True)
class Metrics:
    """Counts and rates for one set of records. None means 'Not estimable'."""

    n: int
    positives: int
    negatives: int
    tp: int
    fp: int
    tn: int
    fn: int
    predicted_positive: int
    accuracy: float | None
    sensitivity: float | None
    specificity: float | None
    fpr: float | None
    fnr: float | None
    selection_rate: float | None
    precision: float | None
    f1: float | None
    reasons: dict[str, str] = field(default_factory=dict)  # metric -> why not estimable


METRIC_LABELS = {
    "accuracy": "Accuracy",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "fpr": "False-positive rate",
    "fnr": "False-negative rate",
    "selection_rate": "Selection rate",
    "precision": "Precision",
    "f1": "F1 score",
}


def normalize_threshold(threshold: float) -> float:
    """Round the threshold so slider float noise cannot change a comparison."""
    return round(float(threshold), config.THRESHOLD_DECIMALS)


def predict_positive(scores: Sequence[float], threshold: float) -> np.ndarray:
    """Predicted positive when score >= threshold (equality counts as positive)."""
    return np.asarray(scores, dtype=float) >= normalize_threshold(threshold)


def safe_rate(numerator: int, denominator: int) -> float | None:
    """numerator / denominator, or None when the denominator is zero."""
    return None if denominator == 0 else numerator / denominator


def compute_metrics(y_true: Sequence[int], scores: Sequence[float], threshold: float) -> Metrics:
    """Compute all metrics for records with valid labels (0/1) and scores (0-1)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(y) != len(s):
        raise ValueError("y_true and scores must have the same length.")

    pred = predict_positive(s, threshold)
    actual = y == 1
    tp = int((pred & actual).sum())
    fp = int((pred & ~actual).sum())
    tn = int((~pred & ~actual).sum())
    fn = int((~pred & actual).sum())
    n = int(len(y))
    positives, negatives, predicted = tp + fn, tn + fp, tp + fp

    values = {
        "accuracy": safe_rate(tp + tn, n),
        "sensitivity": safe_rate(tp, positives),
        "specificity": safe_rate(tn, negatives),
        "fpr": safe_rate(fp, negatives),
        "fnr": safe_rate(fn, positives),
        "selection_rate": safe_rate(predicted, n),
        "precision": safe_rate(tp, predicted),
        "f1": safe_rate(2 * tp, 2 * tp + fp + fn),
    }

    reasons: dict[str, str] = {}
    if n == 0:
        reasons = {name: NO_RECORDS for name in values}
    else:
        for name in ("sensitivity", "fnr"):
            if values[name] is None:
                reasons[name] = "No actual positive cases in this group (TP + FN = 0)."
        for name in ("specificity", "fpr"):
            if values[name] is None:
                reasons[name] = "No actual negative cases in this group (TN + FP = 0)."
        if values["precision"] is None:
            reasons["precision"] = "No predicted-positive cases (TP + FP = 0)."
        if values["f1"] is None:
            reasons["f1"] = "No actual or predicted positive cases."

    return Metrics(
        n=n, positives=positives, negatives=negatives, tp=tp, fp=fp, tn=tn, fn=fn,
        predicted_positive=predicted, reasons=reasons, **values,
    )
