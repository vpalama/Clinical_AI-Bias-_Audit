"""Entry point. Launch with:  streamlit run app.py"""
from __future__ import annotations

import html

import streamlit as st

import config
from components import audit_report, bias_audit, overview, sidebar, state, styles

st.set_page_config(
    page_title=config.APP_NAME, page_icon=":bar_chart:", layout="wide", initial_sidebar_state="expanded"
)
styles.inject_css()
state.init_state()
sidebar.render()

st.markdown(
    f'<div class="app-title">{html.escape(config.APP_NAME)}</div>'
    f'<div class="app-tagline">{html.escape(config.APP_TAGLINE)}</div>',
    unsafe_allow_html=True,
)

tab_overview, tab_audit, tab_report = st.tabs(config.TAB_LABELS, key=config.TAB_KEY, on_change="rerun")
with tab_overview:
    overview.render()
with tab_audit:
    bias_audit.render()
with tab_report:
    audit_report.render()

st.markdown(f'<div class="app-footer">{html.escape(config.FOOTER_TEXT)}</div>', unsafe_allow_html=True)
