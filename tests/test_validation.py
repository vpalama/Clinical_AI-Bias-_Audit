"""Dataset loading and validation tests."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from modules.data_loader import DataLoadError, load_csv_bytes, sha256_bytes
from modules.validation import validate
from tests.conftest import make_df


def test_supplied_csv_loads(sample_dataset, sample_validation):
    assert sample_dataset.n_rows == 1600 and sample_dataset.n_cols == 7
    assert sample_validation.can_audit
    assert not sample_validation.warnings and not sample_validation.errors


def test_required_columns_detected_and_missing_identified():
    df = make_df([{}]).drop(columns=["score", "age"])
    rep = validate(df)
    assert rep.missing_required == ["score", "age"]
    assert not rep.can_audit
    assert any("score" in e.message and "age" in e.message for e in rep.errors)


def test_missing_values_are_counted():
    df = make_df([{}, {}, {}, {}])
    df.loc[0, "age"] = np.nan
    df.loc[1, "sex"] = np.nan
    df.loc[2, "group"] = ""
    df.loc[3, "label"] = np.nan
    df.loc[0, "score"] = np.nan
    c = validate(df).counts
    assert (c["missing_age"], c["missing_sex"], c["missing_group"]) == (1, 1, 1)
    assert (c["missing_label"], c["missing_score"]) == (1, 1)


def test_invalid_and_missing_labels_are_separate():
    df = make_df([{"label": 2}, {"label": -1}, {"label": "yes"}, {"label": np.nan}, {"label": 1}, {"label": 0}])
    c = validate(df).counts
    assert c["invalid_label"] == 3 and c["missing_label"] == 1


def test_score_problems_are_separate():
    df = make_df([{"score": "abc"}, {"score": 1.2}, {"score": -0.1}, {"score": np.nan}, {"score": 0.5},
                  {"score": 0.0}, {"score": 1.0}])
    c = validate(df).counts
    assert c["nonnumeric_score"] == 1
    assert c["out_of_range_score"] == 2  # boundary values 0 and 1 are valid
    assert c["missing_score"] == 1


def test_age_problems_are_separate():
    df = make_df([{"age": "abc"}, {"age": -5}, {"age": 150}, {"age": np.nan}, {"age": 0}, {"age": 120}])
    c = validate(df).counts
    assert c["nonnumeric_age"] == 1 and c["invalid_age"] == 2 and c["missing_age"] == 1


def test_duplicate_ids_and_arbitrary_categories():
    df = make_df([{"patient_id": "X", "group": "Group C", "sex": "X"}, {"patient_id": "X"}])
    rep = validate(df)
    assert rep.counts["duplicate_ids"] == 2
    msgs = " ".join(i.message for i in rep.warnings)
    assert "share a patient ID" in msgs
    assert "Unexpected" not in msgs


def test_common_sex_labels_are_combined_but_other_categories_are_preserved():
    df = make_df([
        {"sex": "F"}, {"sex": "female"}, {"sex": " Male "}, {"sex": "M"}, {"sex": "Other"},
    ])
    flags = validate(df).flags
    assert flags["sex_value"].tolist() == ["Female", "Female", "Male", "Male", "Other"]


def test_validation_does_not_modify_original():
    df = make_df([{"score": "abc"}, {"age": np.nan}])
    before = df.copy(deep=True)
    validate(df)
    pd.testing.assert_frame_equal(df, before)


def test_sha256_uses_original_bytes():
    raw = b"patient_id,group\nP1,Group A\n"
    assert sha256_bytes(raw) == hashlib.sha256(raw).hexdigest()
    ds = load_csv_bytes(raw, "a.csv")
    assert ds.sha256 == hashlib.sha256(raw).hexdigest()
    assert load_csv_bytes(raw + b"P2,Group B\n", "a.csv").sha256 != ds.sha256


def test_bad_files_raise_friendly_error():
    for raw in (b"", b"   \n"):
        try:
            load_csv_bytes(raw, "empty.csv")
        except DataLoadError:
            pass
        else:
            raise AssertionError("expected DataLoadError")
