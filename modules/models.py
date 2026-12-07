"""Shared dataclasses: dataset, validation report and audit settings/results."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# Internally "not estimable" is represented by None. It is turned into text only
# when displayed, so it can never be confused with 0%.
NOT_ESTIMABLE = None


@dataclass(frozen=True)
class LoadedDataset:
    """A loaded CSV. `df` is the original data and is never modified."""

    filename: str
    sha256: str
    source: str  # "sample" or "upload"
    df: pd.DataFrame = field(repr=False, compare=False)

    @property
    def n_rows(self) -> int:
        return int(len(self.df))

    @property
    def n_cols(self) -> int:
        return int(len(self.df.columns))


@dataclass(frozen=True)
class ValidationIssue:
    """One validation finding. level is success, warning, error or info."""

    level: str
    message: str
    count: int = 0


@dataclass
class ValidationReport:
    """Everything the validator found, plus per-record flags used by the audit."""

    n_rows: int
    n_cols: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_required: list[str]
    missing_optional: list[str]
    issues: list[ValidationIssue]
    counts: dict[str, int | None]
    flags: pd.DataFrame = field(repr=False, compare=False, default=None)

    @property
    def can_audit(self) -> bool:
        return not self.missing_required and self.n_rows > 0

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "error"]
