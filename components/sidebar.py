"""Sidebar branding and the synthetic-data notice."""
from __future__ import annotations

import html

import streamlit as st

import config


def render() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="brand-icon" aria-hidden="true"><svg viewBox="0 0 32 32" role="presentation">'
            '<path d="M11 2h10v9h9v10h-9v9H11v-9H2V11h9z"/>'
            '</svg></div>'
            '<div class="brand">Clinical AI<br>Bias Audit</div>'
            '<div class="brand-rule"></div>'
            f'<div class="brand-sub">{html.escape(config.APP_SUBTITLE)}</div>',
            unsafe_allow_html=True,
        )
