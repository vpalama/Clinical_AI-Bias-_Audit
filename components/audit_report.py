"""Tab 3: Audit Report."""
from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

import config
from components import state
from components.bias_audit import _error_table, _subgroup_table, fairness_cards
from components.styles import bullet_list, card_title, config_banner, interpretation_sections, note, page_title, section_title
from modules.audit_engine import AuditResult
from modules.formatting import fmt_int, fmt_threshold
from modules.report_generator import PDF_LAYOUT_VERSION, build_pdf


def _pdf_bytes(result: AuditResult) -> bytes:
    cache = st.session_state.pdf_cache
    if cache and cache[:2] == (result.audit_id, PDF_LAYOUT_VERSION):
        return cache[2]
    with st.spinner("Building PDF\u2026"):
        data = build_pdf(result)
    st.session_state.pdf_cache = (result.audit_id, PDF_LAYOUT_VERSION, data)
    return data


def _file_name(result: AuditResult) -> str:
    stamp = re.sub(r"[^0-9]", "", result.analysed_at)[:12]
    s = result.settings
    return f"bias_audit_{s.comparison_key}_t{fmt_threshold(s.threshold)}_{stamp}.pdf"


def _download_disabled() -> None:
    st.download_button(
        "Download PDF Audit Report", data=b"", file_name="audit_report.pdf", mime="application/pdf",
        type="primary", disabled=True, key="dl_disabled",
    )


def render() -> None:
    page_title("Audit Report")
    result: AuditResult | None = st.session_state.audit_result
    status = state.status()

    if status == "none":
        st.info("No completed audit yet. Run an audit on the Bias Audit tab to build the report.")
        _download_disabled()
        return
    if status in ("stale", "invalid"):
        st.warning(
            "**Audit status: needs updating.** The settings on the Bias Audit tab differ from the last completed "
            "audit, so this report is hidden and PDF export is disabled. Run the audit again to refresh it."
        )
        _download_disabled()
        return

    s = result.settings
    config_banner([("Dataset", result.dataset_filename), ("Compare by", s.comparison_label),
                   ("Threshold", fmt_threshold(s.threshold))])
    st.success("Audit status: current \u2014 this report matches the latest completed audit.")

    # A + B. Report summary and fingerprint
    section_title("Report summary")
    summary = pd.DataFrame(
        [
            ("Audit status", "Completed (current)"),
            ("Dataset filename", result.dataset_filename),
            ("Dataset fingerprint (SHA-256)", result.dataset_sha256),
            ("Application version", result.app_version),
            ("Analysis date and time", result.analysed_at),
            ("Selected comparison", f"{s.comparison_label} ({s.comparison_key})"),
            ("Prediction threshold", fmt_threshold(s.threshold)),
            ("Records loaded", fmt_int(result.n_loaded)),
            ("Records analysed", fmt_int(result.n_eligible)),
            ("Records excluded", fmt_int(result.n_excluded)),
        ],
        columns=["Item", "Value"],
    ).set_index("Item")
    st.table(summary)

    # F. Findings
    with st.container(border=True):
        card_title("Findings Summary")
        interpretation_sections(result.findings)

    # D. Gaps
    section_title("Fairness gaps")
    fairness_cards(result)

    # C. Group definitions
    section_title("Group definitions")
    defs = pd.DataFrame(
        [(g.display_name, fmt_int(g.n_loaded), fmt_int(g.metrics.n)) for g in result.groups],
        columns=["Category", "Records loaded", "Records analysed (N)"],
    ).set_index("Category")
    st.table(defs)
    st.caption(f"Comparison column: {s.comparison_key}")
    if s.comparison_key == "group":
        st.caption(config.GROUP_COMPARISON_NOTE)
    if result.age_band_definitions:
        st.caption("Age-band boundaries: " + " \u2022 ".join(result.age_band_definitions))

    # D. Performance
    section_title("Performance results")
    st.table(_subgroup_table(result))
    with st.expander("Subgroup Classification Errors", expanded=False):
        st.table(_error_table(result))
        st.caption("TP: actual 1/predicted 1; FP: actual 0/predicted 1; TN: actual 0/predicted 0; FN: actual 1/predicted 0.")
    if result.n_excluded == 0:
        st.caption(f"Data Quality: All {fmt_int(result.n_loaded)} records were eligible for analysis. No records were excluded.")

    # E. Definitions
    with st.container(border=True):
        card_title("Metric definitions")
        for name, text in config.FAIRNESS_DEFINITIONS:
            st.markdown(f"**{name}.** {text}")
        for name, text in config.METRIC_DEFINITIONS:
            st.markdown(f"- **{name}:** {text}")
        st.caption(config.FAIRNESS_CAVEAT)

    with st.container(border=True):
        card_title("Methods")
        bullet_list([
            f"Predicted positive when score \u2265 {fmt_threshold(s.threshold)}. Metrics are calculated per "
            f"{s.comparison_label.lower()} category using only eligible records (valid label, valid score and a "
            "valid value for the compared attribute). Dataset fingerprint and analysis settings are recorded above."
        ])

    warns = result.data_quality_warnings + result.small_group_flags
    with st.container(border=True):
        card_title("Data-quality warnings")
        if warns:
            bullet_list(warns)
        else:
            st.write("No data-quality warnings were raised.")

    with st.container(border=True):
        card_title("Limitations")
        bullet_list(result.limitations)

    # G. PDF
    st.download_button(
        "Download PDF Audit Report", data=_pdf_bytes(result), file_name=_file_name(result),
        mime="application/pdf", type="primary", key="dl_pdf", on_click="ignore",
    )
    note("The PDF reflects exactly this completed audit.")
