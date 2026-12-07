"""Streamlit session-state helpers: dataset, controls, completed audit and stale check."""
from __future__ import annotations

import streamlit as st

import config
from modules.audit_engine import AuditSettings, audit_status
from modules.data_loader import DataLoadError, load_csv_bytes, load_csv_path, sha256_bytes
from modules.preprocessing import parse_age_starts
from modules.validation import validate

_COMPARISON_LABELS = list(config.COMPARISONS)


def init_state() -> None:
    """Create every session key once (safe to call on each rerun)."""
    defaults = {
        "dataset": None,        # LoadedDataset
        "validation": None,     # ValidationReport
        "load_error": None,     # str | None
        "audit_result": None,   # AuditResult | None
        "pdf_cache": None,      # (audit_id, layout_version, bytes) | None
        "age_starts_text": ", ".join(str(a) for a in config.DEFAULT_AGE_BAND_STARTS),
        "ctl_comparison": _COMPARISON_LABELS[0],
        "ctl_threshold": config.DEFAULT_THRESHOLD,
        "ov_comparison": _COMPARISON_LABELS[0],
        config.TAB_KEY: config.TAB_OVERVIEW,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _set_dataset(dataset) -> None:
    st.session_state.dataset = dataset
    st.session_state.validation = validate(dataset.df)
    st.session_state.load_error = None
    st.session_state.audit_result = None  # a new file invalidates any earlier audit
    st.session_state.pdf_cache = None


def _clear_dataset(error: str | None = None) -> None:
    st.session_state.dataset = None
    st.session_state.validation = None
    st.session_state.load_error = error
    st.session_state.audit_result = None
    st.session_state.pdf_cache = None


def sync_dataset(uploaded) -> None:
    """Load the uploaded file. With nothing uploaded, stay empty (or use the sample if enabled)."""
    current = st.session_state.dataset
    try:
        if uploaded is not None:
            raw = uploaded.getvalue()
            if (
                current is None
                or current.source != "upload"
                or current.sha256 != sha256_bytes(raw)
                or current.filename != uploaded.name
            ):
                _set_dataset(load_csv_bytes(raw, uploaded.name, "upload"))
        elif config.AUTOLOAD_SAMPLE:
            if current is None or current.source != "sample":
                _set_dataset(load_csv_path(config.DEFAULT_DATA_PATH))
        elif current is not None or st.session_state.load_error:
            _clear_dataset()  # the uploaded file was removed: forget its data and audit
    except DataLoadError as exc:
        _clear_dataset(str(exc))


def current_age_starts() -> tuple[tuple[int, ...] | None, str | None]:
    """Parsed age boundaries from the text box, or (None, error message)."""
    try:
        return parse_age_starts(st.session_state.age_starts_text), None
    except ValueError as exc:
        return None, str(exc)


def current_settings() -> AuditSettings | None:
    """Settings from the live widgets (None if the age boundaries are invalid and needed)."""
    label = st.session_state.ctl_comparison
    starts, _ = current_age_starts()
    if config.COMPARISONS[label] == "age" and starts is None:
        return None
    return AuditSettings.create(label, st.session_state.ctl_threshold, starts)


def status() -> str:
    """'none', 'invalid', 'stale' or 'current'."""
    dataset = st.session_state.dataset
    return audit_status(
        st.session_state.audit_result,
        current_settings(),
        dataset.sha256 if dataset else None,
    )


def go_to_tab(label: str) -> None:
    """Button callback: switch the main tab."""
    st.session_state[config.TAB_KEY] = label
