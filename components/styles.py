"""Custom CSS (navy sidebar, teal accents) and small HTML helpers."""
from __future__ import annotations

import html

import streamlit as st

import config

_CSS = """
<style>
html, body, .stMarkdown { font-family: "Inter", -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
/* Keep Streamlit's ligature icons on their icon font. A broad [class*="st-"]
   font rule makes labels such as _arrow_right render as overlapping text. */
[data-testid="stExpanderToggleIcon"], [data-testid="stExpanderToggleIcon"] *,
span.material-symbols-rounded, span.material-symbols-outlined,
span.material-icons, span.material-icons-round {
  font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons", sans-serif !important;
  font-weight: normal;
  font-style: normal;
  letter-spacing: normal;
  text-transform: none;
  white-space: nowrap;
  word-wrap: normal;
  direction: ltr;
  -webkit-font-feature-settings: "liga";
  -webkit-font-smoothing: antialiased;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1220px; }

/* Sidebar */
[data-testid="stSidebar"] { background: __NAVY__; }
[data-testid="stSidebar"] * { color: #ffffff; }
.brand { font-size: 1.7rem; font-weight: 800; line-height: 1.15; margin-top: .4rem; }
.brand-icon { margin: .35rem 0 .5rem; }
.brand-icon svg { display: block; width: 2.1rem; height: 2.1rem; }
.brand-icon path { fill: __BRIGHT__; }
.brand-rule { width: 46px; height: 4px; border-radius: 3px; background: __BRIGHT__; margin: .9rem 0 .8rem 0; }
.brand-sub { font-size: 1rem; opacity: .92; }
/* Headings */
.app-title { font-size: 2.35rem; font-weight: 800; color: __NAVY__; line-height: 1.12; margin: 0; }
.app-tagline { font-size: 1.1rem; color: #33415c; margin: .25rem 0 1rem 0; }
.page-title { font-size: 2.05rem; font-weight: 800; color: __NAVY__; margin: .9rem 0 .6rem 0; }
.card-title { font-size: 1.25rem; font-weight: 800; color: __NAVY__; margin: 0 0 .35rem 0; }
.section-title { font-size: 1.35rem; font-weight: 800; color: __NAVY__; margin: 1.1rem 0 .5rem 0; }

/* Tabs */
div[data-baseweb="tab-list"] { gap: 10px; border-bottom: 2px solid __TEAL__; }
div[data-testid="stTabs"] [data-testid="stTab"] {
  background: __TABBG__ !important; border: 1px solid transparent !important; border-radius: 8px;
  padding: .72rem 1.4rem !important; min-height: 3rem; height: auto; white-space: nowrap;
  font-size: 1.45rem !important; font-weight: 800 !important; color: __NAVY__ !important;
}
div[data-testid="stTabs"] [data-testid="stTab"] * {
  font-size: 1.45rem !important; font-weight: 800 !important; line-height: 1.25; color: __NAVY__ !important;
}
div[data-testid="stTabs"] [data-testid="stTab"][data-selected] {
  background: __TEAL__ !important; border: 1px solid __TEAL__ !important; border-radius: 8px;
  color: #ffffff !important;
}
div[data-testid="stTabs"] [data-testid="stTab"][data-selected] * { color: #ffffff !important; }
div[data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator { display: none !important; }

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; border-color: __BORDER__; background: #ffffff; }
.interpretation-item { margin: 0 0 .85rem 0; line-height: 1.5; }
.interpretation-item:last-child { margin-bottom: 0; }
.interpretation-item strong { display: block; color: __NAVY__; margin-bottom: .15rem; }
.interpretation-item p { margin: 0; }
div[data-testid="stMarkdownContainer"] ul { padding-left: 1.35rem; }
div[data-testid="stMarkdownContainer"] li::marker { color: __TEAL__; font-size: 1.15em; }
[data-testid="stMetric"] { background: __TINT__; border: 1px solid __TBORDER__; border-radius: 12px; padding: 14px 18px; }
[data-testid="stMetricLabel"] p { font-weight: 700; color: __NAVY__; font-size: .95rem; }
[data-testid="stMetricValue"] { color: __TEAL__; font-weight: 800; }
[data-testid="stMetricValue"] > div { white-space: normal; overflow: visible; text-overflow: clip; }

/* Buttons */
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"],
[data-testid="stDownloadButton"] button { background: __TEAL__; border: 1px solid __TEAL__; color: #ffffff;
  border-radius: 8px; font-weight: 700; padding: .55rem 1.2rem; }
[data-testid="stFileUploader"] button { background: __TEAL__; border: 1px solid __TEAL__; color: #ffffff;
  border-radius: 8px; font-weight: 700; }
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stDownloadButton"] button:hover { background: #016b61; border-color: #016b61; color: #ffffff; }
[data-testid="stFileUploader"] button:hover { background: #016b61; border-color: #016b61; color: #ffffff; }
.stButton > button:disabled, [data-testid="stDownloadButton"] button:disabled { opacity: .45; }

/* Tables */
[data-testid="stTable"] table { border-collapse: collapse; width: 100%; border: 1px solid __BORDER__; }
[data-testid="stTable"] thead th { background: #e8ebee; color: __NAVY__; font-weight: 700; }
[data-testid="stTable"] th, [data-testid="stTable"] td { padding: .55rem .8rem; border-bottom: 1px solid #e6ebf1; }

/* Banners and notes */
.warn-banner { background: __WARNBG__; color: __WARNTEXT__; border-radius: 10px; padding: .8rem 1rem; font-weight: 700; margin: .6rem 0; }
.config-banner { background: #e2f1ef; color: __NAVY__; border-radius: 10px; padding: .7rem 1rem; margin: .4rem 0 .6rem 0; }
.note { color: __MUTED__; font-style: italic; font-size: .9rem; margin: .2rem 0 .6rem 0; }
.check-line { display: flex; align-items: flex-start; gap: .5rem; margin: .15rem 0; font-size: .95rem; line-height: 1.45; }
.check-icon { flex: 0 0 1.25rem; width: 1.25rem; text-align: center; line-height: 1.45; color: __TEAL__; }
.check-text { min-width: 0; overflow-wrap: anywhere; }
.app-footer { border-top: 1px solid __BORDER__; padding-top: .7rem; color: __MUTED__; text-align: center;
  font-size: .85rem; margin-top: 2rem; }
.mono { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .8rem; word-break: break-all; }
</style>
"""


def inject_css() -> None:
    css = _CSS
    for token, value in {
        "__NAVY__": config.COLOR_NAVY, "__TEAL__": config.COLOR_TEAL, "__BRIGHT__": config.COLOR_TEAL_BRIGHT,
        "__TINT__": config.COLOR_TEAL_TINT, "__TBORDER__": config.COLOR_TEAL_BORDER,
        "__TABBG__": config.COLOR_TAB_INACTIVE, "__BORDER__": config.COLOR_BORDER,
        "__WARNBG__": config.COLOR_WARNING_BG, "__WARNTEXT__": config.COLOR_WARNING_TEXT,
        "__MUTED__": config.COLOR_MUTED,
    }.items():
        css = css.replace(token, value)
    st.markdown(css, unsafe_allow_html=True)


def page_title(text: str) -> None:
    st.markdown(f'<div class="page-title">{html.escape(text)}</div>', unsafe_allow_html=True)


def card_title(text: str) -> None:
    st.markdown(f'<div class="card-title">{html.escape(text)}</div>', unsafe_allow_html=True)


def section_title(text: str) -> None:
    st.markdown(f'<div class="section-title">{html.escape(text)}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{html.escape(text)}</div>', unsafe_allow_html=True)


def warn_banner(text: str) -> None:
    st.markdown(f'<div class="warn-banner">\u26a0\ufe0f {html.escape(text)}</div>', unsafe_allow_html=True)


def config_banner(parts: list[tuple[str, str]]) -> None:
    inner = " &nbsp;|&nbsp; ".join(f"<b>{html.escape(k)}:</b> {html.escape(v)}" for k, v in parts)
    st.markdown(f'<div class="config-banner">{inner}</div>', unsafe_allow_html=True)


def bullet_list(items: list[str]) -> None:
    """Render text-only bullet items with the app's teal accent."""
    content = "".join(f"<li>{html.escape(item)}</li>" for item in items)
    st.markdown(f'<ul class="teal-bullet-list">{content}</ul>', unsafe_allow_html=True)


def interpretation_sections(sections: list[str]) -> None:
    """Render heading/body pairs as spaced, bold-headed paragraphs."""
    rendered = []
    for section in sections:
        heading, _, body = section.partition("\n")
        rendered.append(
            '<div class="interpretation-item"><strong>' + html.escape(heading) + '</strong>'
            '<p>' + html.escape(body) + '</p></div>'
        )
    st.markdown("".join(rendered), unsafe_allow_html=True)
