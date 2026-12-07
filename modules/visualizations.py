"""Plotly dashboard charts and Matplotlib report images (same data, same palette)."""
from __future__ import annotations

import io

import plotly.graph_objects as go

import config
from modules.formatting import fmt_pct, is_none

CHART_METRICS = {
    "sensitivity": "Sensitivity by group",
    "fpr": "False-positive rate by group",
    "selection_rate": "Selection rate by group",
}


def _series(groups: list, metric: str) -> tuple[list[str], list[float | None]]:
    names = [g.display_name for g in groups]
    values = [getattr(g.metrics, metric) for g in groups]
    return names, values


def metric_chart(groups: list, metric: str) -> go.Figure:
    """Horizontal teal bar chart (0-100%). Not-estimable groups get a grey label, not a bar."""
    names, values = _series(groups, metric)
    xs = [0 if is_none(v) else v * 100 for v in values]
    colors = [config.COLOR_GREY_BAR if is_none(v) else config.COLOR_TEAL for v in values]
    labels = [fmt_pct(v) for v in values]

    fig = go.Figure(
        go.Bar(
            x=xs, y=names, orientation="h", marker_color=colors,
            text=labels, textposition="outside", cliponaxis=False,
            textfont=dict(color=config.COLOR_NAVY, size=13),
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        height=110 + 52 * max(len(names), 1),
        margin=dict(l=10, r=70, t=10, b=30),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color=config.COLOR_NAVY),
        xaxis=dict(range=[0, 100], ticksuffix="%", gridcolor="#e6ebf1", zeroline=False),
        yaxis=dict(autorange="reversed", showgrid=False),
        showlegend=False, bargap=0.35,
    )
    return fig


def metric_chart_png(groups: list, metric: str, title: str) -> bytes:
    """Static PNG of the same chart for the PDF (no GUI backend required)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    names, values = _series(groups, metric)
    n = max(len(names), 1)
    fig = Figure(figsize=(6.5, 0.9 + 0.5 * n), dpi=200)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    xs = [0 if is_none(v) else v * 100 for v in values]
    colors = [config.COLOR_GREY_BAR if is_none(v) else config.COLOR_TEAL for v in values]
    ypos = list(range(len(names)))
    ax.barh(ypos, xs, color=colors, height=0.55)
    for y, v in zip(ypos, values):
        x = 0 if is_none(v) else v * 100
        ax.text(x + 1.5, y, fmt_pct(v), va="center", fontsize=9, color=config.COLOR_NAVY)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=9, color=config.COLOR_NAVY)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{t}%" for t in range(0, 101, 20)], fontsize=8, color=config.COLOR_MUTED)
    ax.grid(axis="x", color="#e6ebf1")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(config.COLOR_BORDER)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=config.COLOR_NAVY)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()
