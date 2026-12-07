"""Column, missing-value, label, score and age validation.

`build_flags` produces one row of boolean flags and parsed values per record.
Both the validation report and the analysis eligibility rules use those flags,
so the numbers shown on the Data Overview tab always match what the audit does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from modules.models import ValidationIssue, ValidationReport


def _is_missing(series: pd.Series) -> pd.Series:
    """True where a value is empty, NaN or a recognised 'missing' token."""
    as_text = series.astype("string").str.strip().str.lower()
    miss = series.isna().to_numpy() | as_text.isin(config.MISSING_TOKENS).to_numpy(dtype=bool)
    return pd.Series(miss, index=series.index, dtype=bool)


def _parse_numeric(series: pd.Series, missing: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (numeric values, non-numeric flag). Missing values are not 'non-numeric'."""
    s = series
    if not pd.api.types.is_numeric_dtype(s):
        s = s.astype("string").str.strip()
    parsed = pd.to_numeric(s.where(~missing), errors="coerce")
    values = pd.Series(
        parsed.to_numpy(dtype="float64", na_value=np.nan), index=series.index, dtype="float64"
    )
    nonnumeric = (~missing) & values.isna()
    return values, nonnumeric


def build_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Per-record validity flags and parsed values (the original df is untouched)."""
    idx = df.index
    absent = pd.Series(np.nan, index=idx, dtype="float64")

    def col(name: str) -> pd.Series:
        return df[name] if name in df.columns else absent

    flags = pd.DataFrame(index=idx)

    # label: must be numeric 0 or 1
    miss = _is_missing(col("label"))
    num, _ = _parse_numeric(col("label"), miss)
    valid = num.isin([0.0, 1.0])
    flags["label_missing"] = miss
    flags["label_invalid"] = (~miss) & (~valid)
    flags["label_ok"] = (~miss) & valid
    flags["label_value"] = num

    # score: numeric and 0 <= score <= 1
    miss = _is_missing(col("score"))
    num, nonnum = _parse_numeric(col("score"), miss)
    in_range = (num >= 0) & (num <= 1)  # NaN and +/-inf compare False
    flags["score_missing"] = miss
    flags["score_nonnumeric"] = nonnum
    flags["score_out_of_range"] = (~miss) & (~nonnum) & (~in_range)
    flags["score_ok"] = (~miss) & (~nonnum) & in_range
    flags["score_value"] = num

    # age: numeric and within the plausible range
    miss = _is_missing(col("age"))
    num, nonnum = _parse_numeric(col("age"), miss)
    plausible = (num >= config.AGE_MIN_VALID) & (num <= config.AGE_MAX_VALID)
    flags["age_missing"] = miss
    flags["age_nonnumeric"] = nonnum
    flags["age_invalid"] = (~miss) & (~nonnum) & (~plausible)
    flags["age_ok"] = (~miss) & (~nonnum) & plausible
    flags["age_value"] = num

    # sex and group: any non-empty text is a category
    for name in ("sex", "group"):
        series = col(name)
        miss = _is_missing(series)
        text = series.astype("string").str.strip()
        if name == "sex":
            aliases = text.str.casefold().map(
                {"f": "Female", "female": "Female", "m": "Male", "male": "Male"}
            )
            text = aliases.fillna(text)
        text = text.astype(object)
        flags[f"{name}_missing"] = miss
        flags[f"{name}_ok"] = ~miss
        flags[f"{name}_value"] = text.where(~miss, None)

    return flags


def _count(flags: pd.DataFrame, column: str) -> int:
    return int(flags[column].sum())


def validate(df: pd.DataFrame) -> ValidationReport:
    """Validate a DataFrame and return an explicit, countable report."""
    columns = [str(c) for c in df.columns]
    missing_required = [c for c in config.REQUIRED_COLUMNS if c not in columns]
    missing_optional = [c for c in config.OPTIONAL_COLUMNS if c not in columns]
    flags = build_flags(df)
    issues: list[ValidationIssue] = []
    counts: dict[str, int | None] = {}

    def present(name: str) -> bool:
        return name in columns

    if len(df) == 0:
        issues.append(ValidationIssue("error", "The file has column headers but no records."))

    if missing_required:
        issues.append(
            ValidationIssue(
                "error",
                "Required column(s) missing: "
                + ", ".join(f"`{c}`" for c in missing_required)
                + ". The audit cannot run until they are added.",
                len(missing_required),
            )
        )
    else:
        issues.append(ValidationIssue("success", "All required columns are present."))
    if missing_optional:
        issues.append(
            ValidationIssue(
                "info",
                "Optional column(s) not found: "
                + ", ".join(f"`{c}`" for c in missing_optional)
                + ". They are not needed for the audit.",
            )
        )

    # Counts keyed for the UI and the report
    counts.update(
        {
            "missing_age": _count(flags, "age_missing") if present("age") else None,
            "nonnumeric_age": _count(flags, "age_nonnumeric") if present("age") else None,
            "invalid_age": _count(flags, "age_invalid") if present("age") else None,
            "missing_sex": _count(flags, "sex_missing") if present("sex") else None,
            "missing_group": _count(flags, "group_missing") if present("group") else None,
            "missing_label": _count(flags, "label_missing") if present("label") else None,
            "invalid_label": _count(flags, "label_invalid") if present("label") else None,
            "missing_score": _count(flags, "score_missing") if present("score") else None,
            "nonnumeric_score": _count(flags, "score_nonnumeric") if present("score") else None,
            "out_of_range_score": _count(flags, "score_out_of_range") if present("score") else None,
        }
    )

    def report(ok_message: str, items: list[tuple[str, str]], active: bool) -> None:
        """items = [(count key, warning template with {n})]."""
        if not active:
            return
        found = [(counts[k], tpl) for k, tpl in items if counts[k]]
        if not found:
            issues.append(ValidationIssue("success", ok_message))
        for n, tpl in found:
            issues.append(ValidationIssue("warning", tpl.format(n=f"{n:,}"), int(n)))

    report(
        "All outcome labels are valid (0 or 1).",
        [
            ("missing_label", "{n} records have missing outcome labels."),
            ("invalid_label", "{n} records have invalid outcome labels (not 0 or 1)."),
        ],
        present("label"),
    )
    report(
        "All prediction scores are numeric and within 0\u20131.",
        [
            ("missing_score", "{n} records have missing prediction scores."),
            ("nonnumeric_score", "{n} records have non-numeric prediction scores."),
            ("out_of_range_score", "{n} records contain scores outside the permitted 0\u20131 range."),
        ],
        present("score"),
    )
    report(
        "All ages are valid numbers.",
        [
            ("missing_age", "{n} records have missing age values."),
            ("nonnumeric_age", "{n} records have non-numeric age values."),
            (
                "invalid_age",
                "{n} records have ages outside "
                f"{config.AGE_MIN_VALID}\u2013{config.AGE_MAX_VALID}.",
            ),
        ],
        present("age"),
    )
    report("No missing sex values.", [("missing_sex", "{n} records have missing sex values.")], present("sex"))
    report(
        "No missing group values.",
        [("missing_group", "{n} records have missing group values.")],
        present("group"),
    )

    # Optional extra checks
    if present("patient_id"):
        ids = df["patient_id"].astype("string").str.strip()
        ids = ids[~ids.isna() & (ids != "")]
        dup_rows = int(ids.duplicated(keep=False).sum())
        counts["duplicate_ids"] = dup_rows
        if dup_rows:
            n_ids = int(ids[ids.duplicated(keep=False)].nunique())
            issues.append(
                ValidationIssue(
                    "warning",
                    f"{dup_rows:,} records share a patient ID with another record ({n_ids:,} duplicated IDs).",
                    dup_rows,
                )
            )
        else:
            issues.append(ValidationIssue("success", "No duplicate patient IDs."))
    else:
        counts["duplicate_ids"] = None

    for name in config.NUMERIC_COLUMNS:
        if present(name) and not pd.api.types.is_numeric_dtype(df[name]):
            issues.append(
                ValidationIssue(
                    "warning",
                    f"Column `{name}` was read as text because it contains non-numeric values.",
                )
            )

    return ValidationReport(
        n_rows=int(len(df)),
        n_cols=int(len(df.columns)),
        columns=columns,
        dtypes={str(c): str(t) for c, t in df.dtypes.items()},
        missing_required=missing_required,
        missing_optional=missing_optional,
        issues=issues,
        counts=counts,
        flags=flags,
    )
