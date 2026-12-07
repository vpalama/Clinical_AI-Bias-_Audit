"""Eligibility, exclusion tracking and age-band tests."""
from __future__ import annotations

import numpy as np
import pytest

from modules.preprocessing import (
    age_band_labels, assign_age_band, build_eligibility, describe_age_bands, parse_age_starts,
)
from modules.validation import validate
from tests.conftest import make_df


def _elig(df, key, starts=(18, 40, 60)):
    return build_eligibility(df, validate(df).flags, key, starts)


def test_missing_age_does_not_exclude_from_sex_comparison():
    df = make_df([{"age": np.nan}, {"age": 30}])
    assert _elig(df, "sex").n_eligible == 2
    assert _elig(df, "age").n_eligible == 1


def test_missing_sex_does_not_exclude_from_group_comparison():
    df = make_df([{"sex": np.nan}, {}])
    assert _elig(df, "group").n_eligible == 2
    assert _elig(df, "sex").n_eligible == 1


def test_missing_group_does_not_exclude_from_sex_comparison():
    df = make_df([{"group": np.nan}, {}])
    assert _elig(df, "sex").n_eligible == 2
    assert _elig(df, "group").n_eligible == 1


def test_bad_label_or_score_excludes_everywhere():
    df = make_df([{"label": 3}, {"score": 1.5}, {"score": "x"}, {}])
    for key in ("group", "sex", "age"):
        assert _elig(df, key).n_eligible == 1


def test_reason_counts_overlap_but_unique_total_is_correct():
    df = make_df([{"label": np.nan, "score": np.nan}, {}])
    e = _elig(df, "group")
    assert e.reason_counts["Missing label"] == 1 and e.reason_counts["Missing score"] == 1
    assert sum(e.reason_counts.values()) == 2 and e.n_excluded == 1
    assert e.n_loaded == 2 and e.n_eligible == 1


def test_group_sizes_and_missing_category_counts():
    df = make_df([{"group": "Group A"}, {"group": "Group A"}, {"group": "Group B"}, {"group": np.nan}])
    e = _elig(df, "group")
    assert e.loaded_counts == {"Group A": 2, "Group B": 1} and e.n_missing_category == 1


def test_age_band_boundaries_are_non_overlapping():
    import pandas as pd
    ages = pd.Series([17, 17.9, 18, 39, 39.5, 40, 59, 60, 85])
    out = assign_age_band(ages, (18, 40, 60)).tolist()
    assert out == ["Under 18", "Under 18", "18\u201339", "18\u201339", "18\u201339", "40\u201359", "40\u201359", "60+", "60+"]
    assert age_band_labels((18, 40, 60)) == ["Under 18", "18\u201339", "40\u201359", "60+"]
    assert len(describe_age_bands((18, 40, 60))) == 4


def test_empty_age_bands_stay_visible():
    df = make_df([{"age": 50}])
    assert _elig(df, "age").loaded_counts == {"Under 18": 0, "18\u201339": 0, "40\u201359": 1, "60+": 0}


@pytest.mark.parametrize("text,expected", [("18, 40, 60", (18, 40, 60)), ("30", (30,)), ("18 40;60", (18, 40, 60))])
def test_parse_age_starts_ok(text, expected):
    assert parse_age_starts(text) == expected


@pytest.mark.parametrize("text", ["", "a, b", "40, 18", "18, 18", "-5, 10", "10, 500"])
def test_parse_age_starts_errors(text):
    with pytest.raises(ValueError):
        parse_age_starts(text)
