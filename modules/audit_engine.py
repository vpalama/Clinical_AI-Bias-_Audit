"""Orchestrates one audit: eligibility, metrics, fairness gaps and findings."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime

import config
from modules.findings import build_findings, small_group_flags
from modules.fairness import FairnessResult, compute_fairness
from modules.metrics import Metrics, compute_metrics, normalize_threshold
from modules.models import LoadedDataset, ValidationReport
from modules.preprocessing import build_eligibility, describe_age_bands, display_category


class AuditBlockedError(Exception):
    """Raised when the dataset cannot be audited (for example a required column is missing)."""


@dataclass(frozen=True)
class AuditSettings:
    """The exact settings an audit was run with. Compared to detect stale results."""

    comparison_label: str
    comparison_key: str
    threshold: float
    age_starts: tuple[int, ...] = ()

    @classmethod
    def create(
        cls, comparison_label: str, threshold: float, age_starts: tuple[int, ...] | None = None
    ) -> "AuditSettings":
        key = config.COMPARISONS[comparison_label]
        # Age boundaries only matter for age comparisons, so changing them must
        # not mark a group or sex audit as stale.
        starts = tuple(age_starts or config.DEFAULT_AGE_BAND_STARTS) if key == "age" else ()
        return cls(comparison_label, key, normalize_threshold(threshold), starts)


@dataclass
class GroupResult:
    """One comparison category."""

    name: str  # raw value in the data
    display_name: str
    n_loaded: int  # records with a valid attribute value
    metrics: Metrics  # computed on eligible records only (metrics.n = records used)


@dataclass
class AuditResult:
    """A completed audit, tied to its exact settings and dataset."""

    audit_id: str
    settings: AuditSettings
    dataset_filename: str
    dataset_sha256: str
    app_version: str
    analysed_at: str
    n_loaded: int
    n_eligible: int
    n_excluded: int
    reason_counts: dict[str, int]
    overall: Metrics
    groups: list[GroupResult]
    fairness: FairnessResult
    age_band_definitions: list[str]
    findings: list[str]
    review_warning: str
    data_quality_warnings: list[str]
    small_group_flags: list[str]
    limitations: list[str] = field(default_factory=lambda: list(config.LIMITATIONS))


def audit_status(
    result: AuditResult | None, settings: AuditSettings | None, dataset_sha256: str | None
) -> str:
    """'none', 'invalid', 'stale' or 'current' for the latest audit vs live settings."""
    if result is None:
        return "none"
    if settings is None:
        return "invalid"
    if settings != result.settings or dataset_sha256 != result.dataset_sha256:
        return "stale"
    return "current"


def run_audit(
    dataset: LoadedDataset, validation: ValidationReport, settings: AuditSettings
) -> AuditResult:
    """Run an audit with the given settings. Raises AuditBlockedError if not possible."""
    if not validation.can_audit:
        missing = ", ".join(validation.missing_required) or "records"
        raise AuditBlockedError(f"The audit cannot run. Please fix: {missing}.")

    flags = validation.flags
    key = settings.comparison_key
    starts = settings.age_starts or config.DEFAULT_AGE_BAND_STARTS
    elig = build_eligibility(dataset.df, flags, key, starts)

    def metrics_for(mask) -> Metrics:
        return compute_metrics(
            flags.loc[mask, "label_value"].astype(int).to_numpy(),
            flags.loc[mask, "score_value"].to_numpy(),
            settings.threshold,
        )

    overall = metrics_for(elig.mask)
    groups = [
        GroupResult(
            name=cat,
            display_name=display_category(key, cat),
            n_loaded=elig.loaded_counts[cat],
            metrics=metrics_for(elig.mask & (elig.categories == cat)),
        )
        for cat in elig.category_order
    ]
    fairness = compute_fairness({g.display_name: g.metrics for g in groups})
    findings = build_findings(
        comparison_label=settings.comparison_label,
        threshold=settings.threshold,
        n_loaded=elig.n_loaded,
        n_eligible=elig.n_eligible,
        n_excluded=elig.n_excluded,
        reason_counts=elig.reason_counts,
        overall=overall,
        groups=groups,
        fairness=fairness,
    )
    measured_gaps = (fairness.demographic_parity.value, fairness.equal_opportunity.value, fairness.fpr_gap.value)
    if any(value is None for value in measured_gaps):
        review_warning = "Some fairness gaps could not be estimated; review the available results and group data."
    elif any(value > 0 for value in measured_gaps):
        review_warning = config.REVIEW_WARNING
    else:
        review_warning = "No differences were observed in the measured fairness gaps."
    return AuditResult(
        audit_id=uuid.uuid4().hex,
        settings=settings,
        dataset_filename=dataset.filename,
        dataset_sha256=dataset.sha256,
        app_version=config.APP_VERSION,
        analysed_at=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        n_loaded=elig.n_loaded,
        n_eligible=elig.n_eligible,
        n_excluded=elig.n_excluded,
        reason_counts=elig.reason_counts,
        overall=overall,
        groups=groups,
        fairness=fairness,
        age_band_definitions=describe_age_bands(tuple(starts)) if key == "age" else [],
        findings=findings,
        review_warning=review_warning,
        data_quality_warnings=[i.message for i in validation.warnings] + [
            f"No eligible records are available for the {g.display_name} "
            f"{'age ' if key == 'age' else ''}group. Performance metrics cannot be estimated for this category. "
            "The group is excluded from fairness-gap calculations requiring numerical estimates."
            for g in groups if g.metrics.n == 0
        ],
        small_group_flags=small_group_flags(groups),
        limitations=_limitations_for(settings),
    )


def _limitations_for(settings: AuditSettings) -> list[str]:
    """Return limitations that describe the comparison used for this audit."""
    comparison_limitations = {
        "group": config.GROUP_COMPARISON_LIMITATION,
        "sex": "Sex categories reflect the recorded values in this dataset and may not capture the full range of sex or gender identities.",
        "age": "Age bands are analytical categories defined by the selected age boundaries; people within a band may still have different clinical characteristics.",
    }
    limitations = list(config.LIMITATIONS)
    limitations.insert(1, comparison_limitations[settings.comparison_key])
    return limitations
