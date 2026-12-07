"""Shared pytest fixtures, including small hand-checkable and deliberately corrupted datasets."""
from __future__ import annotations

import pandas as pd
import pytest

import config
from modules.data_loader import load_csv_path
from modules.validation import validate


@pytest.fixture(scope="session")
def sample_dataset():
    if not config.DEFAULT_DATA_PATH.exists():
        pytest.skip("data/simulated_patients.csv is not present")
    return load_csv_path(config.DEFAULT_DATA_PATH)


@pytest.fixture(scope="session")
def sample_validation(sample_dataset):
    return validate(sample_dataset.df)


def make_df(rows: list[dict]) -> pd.DataFrame:
    """Build a DataFrame with all seven columns, filling defaults for omitted keys."""
    base = {"patient_id": "P", "group": "Group A", "sex": "F", "age": 50, "severity": 0.0, "label": 0, "score": 0.1}
    out = []
    for i, r in enumerate(rows):
        row = {**base, **r}
        if "patient_id" not in r:
            row["patient_id"] = f"P{i:03d}"
        out.append(row)
    return pd.DataFrame(out)


@pytest.fixture
def small_df() -> pd.DataFrame:
    """Hand-checkable: Group A has 4 records, Group B has 4 records (threshold 0.5)."""
    return make_df([
        # Group A: 2 positives (0.9 hit, 0.2 miss), 2 negatives (0.6 false alarm, 0.1 correct)
        {"group": "Group A", "sex": "F", "age": 25, "label": 1, "score": 0.9},
        {"group": "Group A", "sex": "M", "age": 45, "label": 1, "score": 0.2},
        {"group": "Group A", "sex": "F", "age": 65, "label": 0, "score": 0.6},
        {"group": "Group A", "sex": "M", "age": 30, "label": 0, "score": 0.1},
        # Group B: 2 positives (both missed), 2 negatives (both correct)
        {"group": "Group B", "sex": "F", "age": 41, "label": 1, "score": 0.4},
        {"group": "Group B", "sex": "M", "age": 70, "label": 1, "score": 0.3},
        {"group": "Group B", "sex": "F", "age": 22, "label": 0, "score": 0.2},
        {"group": "Group B", "sex": "M", "age": 58, "label": 0, "score": 0.5},
    ])
