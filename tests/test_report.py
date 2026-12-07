"""PDF report tests."""
from __future__ import annotations

import io
import re

import pytest
from pypdf import PdfReader

from modules.audit_engine import AuditSettings, run_audit
from components.bias_audit import _subgroup_table
from modules.data_loader import load_csv_bytes
from modules.formatting import fmt_pp
from modules.report_generator import build_pdf
from modules.validation import validate


def _text(pdf: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf))
    return "\n".join(p.extract_text() for p in reader.pages)


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


@pytest.fixture(scope="module")
def result(sample_dataset, sample_validation):
    return run_audit(sample_dataset, sample_validation, AuditSettings.create("Group", 0.5))


def test_pdf_opens_and_has_charts(result):
    pdf = build_pdf(result)
    assert pdf.startswith(b"%PDF")
    reader = PdfReader(io.BytesIO(pdf))
    assert len(reader.pages) >= 3
    assert sum(len(p.images) for p in reader.pages) >= 3  # three chart images


def test_group_note_stays_with_its_section(result):
    reader = PdfReader(io.BytesIO(build_pdf(result)))
    pages = [page.extract_text() or "" for page in reader.pages]
    section_page = next(i for i, text in enumerate(pages) if "Group definitions" in text)
    note_page = next(i for i, text in enumerate(pages) if "Group values are treated" in text)
    assert section_page == note_page


def test_pdf_contains_all_required_metadata(result):
    text = _text(build_pdf(result))
    flat = _norm(text)
    assert result.dataset_sha256 in flat
    for needle in ("simulated_patients.csv", "Research demonstration", result.app_version, result.analysed_at,
                   "Group", "0.50", "Group A", "Group B", "Group values are treated as the categories",
                   "Records loaded", "Records analysed", "Unique excluded", "Overall performance",
                   "Subgroup performance", "Demographic parity gap", "Equal opportunity gap",
                   "Equalized odds gap", "Findings summary", "Metric definitions",
                   "Data-quality warnings", "Research limitations", "Precision", "F1 score",
                   "Subgroup classification errors", "TP", "FP", "TN", "FN", result.audit_id):
        assert _norm(needle) in flat, needle


def test_pdf_reflects_exact_audit_values(result):
    text = _text(build_pdf(result))
    assert fmt_pp(result.fairness.equal_opportunity.value) in text
    assert fmt_pp(result.fairness.demographic_parity.value) in text
    assert fmt_pp(result.fairness.equalized_odds.value) in text
    assert {"Precision", "F1 score"}.issubset(_subgroup_table(result).columns)
    for group in result.groups:
        for value in (group.metrics.precision, group.metrics.f1):
            if value is not None:
                assert f"{value:.1%}" in text


def test_pdf_differs_by_settings_and_never_mixes_audits(sample_dataset, sample_validation, result):
    other = run_audit(sample_dataset, sample_validation, AuditSettings.create("Sex", 0.30))
    t1, t2 = _text(build_pdf(result)), _text(build_pdf(other))
    assert "0.30" in t2 and "Female" in t2 and "Male" in t2
    assert "0.30" not in t1 and "Female" not in t1
    assert result.audit_id not in t2


@pytest.mark.parametrize(
    ("comparison", "expected_limitation"),
    [
        ("Sex", "Sex categories reflect the recorded values in this dataset"),
        ("Age bands", "Age bands are analytical categories defined by the selected age boundaries"),
    ],
)
def test_comparison_limitations_are_reflected_in_pdf(sample_dataset, sample_validation, comparison,
                                                       expected_limitation):
    result = run_audit(sample_dataset, sample_validation, AuditSettings.create(comparison, 0.5))
    text = _text(build_pdf(result))
    group_limitation = "Group categories reflect the values recorded in this dataset"

    assert any(expected_limitation in limitation for limitation in result.limitations)
    assert group_limitation not in result.limitations
    assert _norm(expected_limitation) in _norm(text)
    assert group_limitation not in text


def test_age_report_lists_boundaries(sample_dataset, sample_validation):
    r = run_audit(sample_dataset, sample_validation, AuditSettings.create("Age bands", 0.5, (30, 50)))
    text = _text(build_pdf(r))
    assert "Age-band boundaries" in text and "Under 30" in text and "50+" in text


def test_pdf_handles_not_estimable_groups():
    import pandas as pd
    df = pd.DataFrame({"patient_id": ["a", "b"], "group": ["Group A", "Group B"], "sex": ["F", "M"],
                       "age": [30, 40], "severity": [0, 0], "label": [0, 0], "score": [0.2, 0.9]})
    ds = load_csv_bytes(df.to_csv(index=False).encode(), "tiny.csv")
    r = run_audit(ds, validate(ds.df), AuditSettings.create("Group", 0.5))
    text = _text(build_pdf(r))
    assert "Not estimable" in text
