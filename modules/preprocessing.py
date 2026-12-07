"""Per-comparison eligibility, age bands and exclusion tracking.

A record is eligible for a comparison when it has a valid label, a valid score
and a valid value for the attribute being compared. A problem with another
attribute (for example a missing age in a sex comparison) never excludes it.
The original data is never modified.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config

_DISPLAY_NAMES = {"sex": {"F": "Female", "M": "Male"}}

CORE_REASONS = [
    ("label_missing", "Missing label"),
    ("label_invalid", "Invalid label (not 0 or 1)"),
    ("score_missing", "Missing score"),
    ("score_nonnumeric", "Non-numeric score"),
    ("score_out_of_range", "Score outside 0\u20131"),
]


def attribute_reasons(key: str) -> list[tuple[str, str]]:
    """Exclusion reasons that apply to the attribute being compared."""
    if key == "group":
        return [("group_missing", "Missing group")]
    if key == "sex":
        return [("sex_missing", "Missing sex")]
    if key == "age":
        return [
            ("age_missing", "Missing age"),
            ("age_nonnumeric", "Non-numeric age"),
            ("age_invalid", f"Invalid age (outside {config.AGE_MIN_VALID}\u2013{config.AGE_MAX_VALID})"),
        ]
    raise ValueError(f"Unknown comparison key: {key!r}")


def display_category(key: str, value: str) -> str:
    """Friendly name for a category value (F -> Female). Unknown values pass through."""
    return _DISPLAY_NAMES.get(key, {}).get(value, value)


# --- Age bands --------------------------------------------------------------

def parse_age_starts(text: str) -> tuple[int, ...]:
    """Parse '18, 40, 60' into (18, 40, 60). Raises ValueError with a clear message."""
    parts = [p for p in re.split(r"[,\s;]+", (text or "").strip()) if p]
    if not parts:
        raise ValueError("Enter at least one age boundary, for example: 18, 40, 60.")
    try:
        values = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError("Age boundaries must be whole numbers separated by commas.") from exc
    if any(v < config.AGE_MIN_VALID or v > config.AGE_MAX_VALID for v in values):
        raise ValueError(
            f"Age boundaries must be between {config.AGE_MIN_VALID} and {config.AGE_MAX_VALID}."
        )
    if values != sorted(set(values)):
        raise ValueError("Age boundaries must be strictly increasing, with no duplicates.")
    return tuple(values)


def age_band_labels(starts: tuple[int, ...]) -> list[str]:
    """Band labels in order, e.g. ['<18', '18\u201339', '40\u201359', '60+']."""
    labels = [f"Under {starts[0]}"]
    for lo, nxt in zip(starts, starts[1:]):
        labels.append(f"{lo}\u2013{nxt - 1}")
    labels.append(f"{starts[-1]}+")
    return labels


def describe_age_bands(starts: tuple[int, ...]) -> list[str]:
    """Exact, human-readable boundary definitions for the UI and the PDF."""
    labels = age_band_labels(starts)
    out = [f"{labels[0]}: age < {starts[0]}"]
    for lo, nxt, lab in zip(starts, starts[1:], labels[1:]):
        out.append(f"{lab}: {lo} \u2264 age < {nxt}")
    out.append(f"{labels[-1]}: age \u2265 {starts[-1]}")
    return out


def assign_age_band(ages: pd.Series, starts: tuple[int, ...]) -> pd.Series:
    """Map numeric ages to band labels (NaN stays NaN)."""
    labels = age_band_labels(starts)
    cut = pd.cut(ages, bins=[-np.inf, *starts, np.inf], labels=labels, right=False)
    return cut.astype(object)


# --- Eligibility --------------------------------------------------------------

@dataclass
class Eligibility:
    """Who is eligible for one comparison, and why the others are not."""

    comparison_key: str
    age_starts: tuple[int, ...] | None
    n_loaded: int
    n_eligible: int
    n_excluded: int  # unique records excluded
    mask: pd.Series  # True where the record is eligible
    categories: pd.Series  # category per record (NaN when attribute missing/invalid)
    category_order: list[str]
    loaded_counts: dict[str, int]  # records per category with a valid attribute value
    n_missing_category: int
    reason_counts: dict[str, int]  # may overlap: one record can have several problems


def build_eligibility(
    df: pd.DataFrame,
    flags: pd.DataFrame,
    key: str,
    age_starts: tuple[int, ...] = config.DEFAULT_AGE_BAND_STARTS,
) -> Eligibility:
    """Compute eligibility masks and exclusion counts for a comparison."""
    if key == "age":
        ages = flags["age_value"].where(flags["age_ok"])
        categories = assign_age_band(ages, age_starts)
        order = age_band_labels(age_starts)
        used_starts: tuple[int, ...] | None = tuple(age_starts)
    elif key in ("group", "sex"):
        categories = flags[f"{key}_value"].where(flags[f"{key}_ok"])
        order = sorted((str(v) for v in categories.dropna().unique()), key=str)
        used_starts = None
    else:
        raise ValueError(f"Unknown comparison key: {key!r}")

    attr_ok = categories.notna()
    mask = flags["label_ok"] & flags["score_ok"] & attr_ok

    reason_counts: dict[str, int] = {}
    for flag, label in CORE_REASONS + attribute_reasons(key):
        reason_counts[label] = int(flags[flag].sum())

    loaded_counts = {c: int((categories == c).sum()) for c in order}
    return Eligibility(
        comparison_key=key,
        age_starts=used_starts,
        n_loaded=int(len(df)),
        n_eligible=int(mask.sum()),
        n_excluded=int((~mask).sum()),
        mask=mask,
        categories=categories,
        category_order=order,
        loaded_counts=loaded_counts,
        n_missing_category=int((~attr_ok).sum()),
        reason_counts=reason_counts,
    )
