"""End-to-end analysis tests: comparisons, group sizes, stale detection, findings."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modules.audit_engine import AuditBlockedError, AuditSettings, audit_status, run_audit
from modules.data_loader import load_csv_bytes
from modules.validation import validate
from tests.conftest import make_df


def _run(df, label="Group", threshold=0.5, starts=None):
    raw = df.to_csv(index=False).encode()
    ds = load_csv_bytes(raw, "t.csv")
    val = validate(ds.df)
    return ds, val, run_audit(ds, val, AuditSettings.create(label, threshold, starts))


def test_group_comparison_hand_checked(small_df):
    _, _, r = _run(small_df)
    a, b = r.groups
    assert (a.display_name, a.metrics.n, b.metrics.n) == ("Group A", 4, 4)
    assert (a.metrics.sensitivity, b.metrics.sensitivity) == (0.5, 0.0)
    assert (a.metrics.fpr, b.metrics.fpr) == (0.5, 0.5)  # B: 0.5 >= 0.5 is a false positive
    assert (a.metrics.selection_rate, b.metrics.selection_rate) == (0.5, 0.25)
    assert r.fairness.equal_opportunity.value == pytest.approx(0.5)
    assert r.fairness.demographic_parity.value == pytest.approx(0.25)
    assert r.fairness.equalized_odds.value == pytest.approx(0.5)
    assert r.overall.n == 8 and r.n_excluded == 0


def test_threshold_changes_results(small_df):
    _, _, low = _run(small_df, threshold=0.0)
    _, _, high = _run(small_df, threshold=1.0)
    assert low.overall.selection_rate == 1.0 and high.overall.selection_rate == 0.0


def test_sex_comparison_keeps_records_with_missing_age(small_df):
    df = small_df.copy()
    df.loc[0, "age"] = np.nan
    _, _, r = _run(df, "Sex")
    assert {g.display_name: g.metrics.n for g in r.groups} == {"Female": 4, "Male": 4}
    assert r.n_eligible == 8


def test_sex_comparison_combines_common_label_variants():
    df = make_df([
        {"sex": "F"}, {"sex": "female"}, {"sex": "M"}, {"sex": "Male"},
    ])
    _, _, result = _run(df, "Sex")
    assert {g.display_name: g.metrics.n for g in result.groups} == {"Female": 2, "Male": 2}


def test_group_comparison_keeps_records_with_missing_sex(small_df):
    df = small_df.copy()
    df.loc[1, "sex"] = np.nan
    _, _, r = _run(df, "Group")
    assert [g.metrics.n for g in r.groups] == [4, 4]


def test_age_comparison_excludes_only_missing_ages(small_df):
    df = small_df.copy()
    df.loc[0, "age"] = np.nan
    _, _, r = _run(df, "Age bands")
    assert r.n_eligible == 7 and r.n_excluded == 1
    assert {g.display_name: g.metrics.n for g in r.groups} == {"Under 18": 0, "18\u201339": 2, "40\u201359": 3, "60+": 2}
    # The empty band stays visible and prevents incomplete fairness gaps.
    assert r.groups[0].metrics.sensitivity is None
    assert r.fairness.equal_opportunity.value is None
    assert "Under 18" in r.fairness.equal_opportunity.reason


def test_custom_age_bands_are_recorded(small_df):
    _, _, r = _run(small_df, "Age bands", starts=(30, 50))
    assert [g.display_name for g in r.groups] == ["Under 30", "30\u201349", "50+"]
    assert r.age_band_definitions[0].startswith("Under 30")


def test_group_with_no_positives_is_visible_and_gap_not_estimable():
    df = make_df([
        {"group": "Group A", "label": 1, "score": 0.9}, {"group": "Group A", "label": 0, "score": 0.1},
        {"group": "Group B", "label": 0, "score": 0.9}, {"group": "Group B", "label": 0, "score": 0.1},
    ])
    _, _, r = _run(df)
    b = r.groups[1]
    assert b.metrics.n == 2 and b.metrics.sensitivity is None
    assert r.fairness.equal_opportunity.value is None and r.fairness.equalized_odds.value is None
    assert r.fairness.demographic_parity.value is not None


def test_single_valid_group_runs_but_gaps_not_estimable():
    df = make_df([{"group": "Group A", "label": 1, "score": 0.9}, {"group": "Group A", "label": 0, "score": 0.1}])
    _, _, r = _run(df)
    assert len(r.groups) == 1 and r.fairness.demographic_parity.value is None
    assert any("two" in f for f in r.findings)


def test_blocked_when_required_column_missing(small_df):
    df = small_df.drop(columns=["score"])
    ds = load_csv_bytes(df.to_csv(index=False).encode(), "t.csv")
    with pytest.raises(AuditBlockedError):
        run_audit(ds, validate(ds.df), AuditSettings.create("Sex", 0.5))


def test_invalid_records_are_excluded_and_counted(small_df):
    df = small_df.copy()
    df.loc[0, "label"] = 7
    df.loc[1, "score"] = 3.0
    _, _, r = _run(df)
    assert r.n_loaded == 8 and r.n_eligible == 6 and r.n_excluded == 2
    assert r.reason_counts["Invalid label (not 0 or 1)"] == 1 and r.reason_counts["Score outside 0\u20131"] == 1


def test_stale_status_transitions(small_df):
    ds, val, r = _run(small_df)
    same = AuditSettings.create("Group", 0.5)
    assert audit_status(None, same, ds.sha256) == "none"
    assert audit_status(r, same, ds.sha256) == "current"
    assert audit_status(r, AuditSettings.create("Group", 0.51), ds.sha256) == "stale"
    assert audit_status(r, AuditSettings.create("Sex", 0.5), ds.sha256) == "stale"
    assert audit_status(r, same, "different-file-hash") == "stale"
    assert audit_status(r, None, ds.sha256) == "invalid"
    # float noise from a slider does not make an audit stale
    assert audit_status(r, AuditSettings.create("Group", 0.5000000001), ds.sha256) == "current"


def test_age_boundaries_only_matter_for_age_audits(small_df):
    ds, _, r = _run(small_df, "Group")
    other = AuditSettings.create("Group", 0.5, (30, 50))
    assert audit_status(r, other, ds.sha256) == "current"
    _, _, ra = _run(small_df, "Age bands")
    assert audit_status(ra, AuditSettings.create("Age bands", 0.5, (30, 50)), ds.sha256) == "stale"


def test_real_data_matches_independent_calculation(sample_dataset, sample_validation):
    df = sample_dataset.df
    r = run_audit(sample_dataset, sample_validation, AuditSettings.create("Group", 0.5))
    for g in r.groups:
        d = df[df["group"] == g.name]
        pred, y = d["score"] >= 0.5, d["label"] == 1
        assert g.metrics.n == len(d) == g.n_loaded
        assert g.metrics.sensitivity == pytest.approx((pred & y).sum() / y.sum())
        assert g.metrics.fpr == pytest.approx((pred & ~y).sum() / (~y).sum())
        assert g.metrics.selection_rate == pytest.approx(pred.mean())
    sens = [g.metrics.sensitivity for g in r.groups]
    assert r.fairness.equal_opportunity.value == pytest.approx(max(sens) - min(sens))


@pytest.mark.parametrize("comparison", ["Group", "Sex", "Age bands"])
@pytest.mark.parametrize("threshold", [0.50, 0.73])
def test_sample_modes_thresholds_and_subgroup_counts(sample_dataset, sample_validation, comparison, threshold):
    original = sample_dataset.df.copy(deep=True)
    result = run_audit(
        sample_dataset, sample_validation, AuditSettings.create(comparison, threshold)
    )
    assert result.settings.threshold == threshold
    assert result.overall.n == result.n_eligible
    for group in result.groups:
        m = group.metrics
        assert m.tp + m.fn == m.positives
        assert m.fp + m.tn == m.negatives
        assert m.precision is None or m.precision == pytest.approx(m.tp / (m.tp + m.fp))
        assert m.f1 is None or m.f1 == pytest.approx(2 * m.tp / (2 * m.tp + m.fp + m.fn))
    pd.testing.assert_frame_equal(sample_dataset.df, original)


def test_sample_age_empty_and_custom_band_configuration(sample_dataset, sample_validation):
    default = run_audit(sample_dataset, sample_validation, AuditSettings.create("Age bands", 0.50))
    under_18 = next(g for g in default.groups if g.display_name == "Under 18")
    assert under_18.metrics.n == 0
    assert default.fairness.equal_opportunity.included_groups == ()
    assert default.fairness.equal_opportunity.value is None
    assert "Under 18" in default.fairness.equal_opportunity.reason
    custom = run_audit(sample_dataset, sample_validation, AuditSettings.create("Age bands", 0.50, (20, 45, 65)))
    assert custom.age_band_definitions != default.age_band_definitions
    assert custom.n_eligible == default.n_eligible


def test_findings_are_dynamic_not_canned(small_df):
    _, _, r1 = _run(small_df, threshold=0.5)
    _, _, r2 = _run(small_df, threshold=0.1)
    text1, text2 = " ".join(r1.findings), " ".join(r2.findings)
    assert text1 != text2
    assert "threshold 0.50" in text1 and "threshold 0.10" in text2
    assert "in this example" not in text1 and "does not establish clinical bias" not in text1
    assert [finding.split("\n", 1)[0] for finding in r1.findings] == [
        "Audit Summary", "Overall Model Performance", "Key Group Differences"
    ]
    assert "Limitations\n" not in text1


def test_review_warning_follows_measured_gaps(small_df):
    tied_df = make_df([
        {"sex": sex, "label": label, "score": score}
        for sex in ("F", "M")
        for label, score in ((1, 0.9), (1, 0.2), (0, 0.6), (0, 0.1))
    ])
    _, _, tied = _run(tied_df, "Sex")
    assert tied.review_warning == "No differences were observed in the measured fairness gaps."
    _, _, differing = _run(small_df)
    assert differing.review_warning == "Observed differences require review; they do not alone establish bias."
    df = make_df([
        {"group": "Group A", "label": 1, "score": 0.9}, {"group": "Group A", "label": 0, "score": 0.1},
        {"group": "Group B", "label": 0, "score": 0.9}, {"group": "Group B", "label": 0, "score": 0.1},
    ])
    _, _, incomplete = _run(df)
    assert "could not be estimated" in incomplete.review_warning
